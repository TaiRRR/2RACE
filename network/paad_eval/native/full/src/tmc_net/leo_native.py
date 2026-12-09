from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path

from .leo_protocol import DIRECTIONS, LeoReportCache
from .leo_tf import FrozenNativeTF
from .leo_ledger import AppendSummary, GeneratedRecord, ledger_row
from .leo_release import resolve_release
from .service_objective import CohortClippedCost
from .leo_gpu import enabled as gpu_enabled, execution_revision, assert_tensorflow_model


class NativeLeo:
    def __init__(self, root, output, seed=2000, gateways=4, horizon=4.0,
                 training=False, checkpoint=None, native_diagnostic=False, b=.5, release_config=None,
                 closeout_evidence=False, resolved_profile=None, model_cache=None, passive=None):
        self.passive = passive
        if self.passive:
            self.passive.bind(self)
            self.passive.phase('dependency_import')
        import numpy as np
        import tensorflow as tf
        from tools.setup_leo import inventory

        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.closeout_evidence = bool(closeout_evidence)
        self.closeout_counts = dict(writes=0, routing_consumptions=0, model_consumptions=0, q_requests=0, vjp_requests=0)
        if self.closeout_evidence:
            for name in ("closeout_report_writes.jsonl", "closeout_native_consumption.jsonl", "closeout_model_calls.jsonl"):
                (self.output / name).touch(exist_ok=False)
        receipt = inventory(self.root)
        (self.output / "assets.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        if not receipt["source_and_assets_present"]:
            raise RuntimeError("Required frozen satellite source/map/weights missing; see assets.json")
        self.np = np
        self.tf = tf
        self.seed = int(seed)
        from .leo_compact import validate_profile, release_config as compact_release
        self.compact = validate_profile(resolved_profile) if resolved_profile is not None else None
        self.full_training_budget = None
        if self.compact and self.compact.get('victim_training_routing_decisions') is not None and training:
            from .fullscale_budget import RoutingTrainingBudget
            self.full_training_budget = RoutingTrainingBudget(self.compact['victim_training_routing_decisions'])
        self.episode_base_training_decisions = 0
        self.model_cache = model_cache if model_cache is not None else {}
        self.persistent_model_hits = self.persistent_model_misses = 0
        self.report_period = self.compact['report_period'] if self.compact else .1
        self.deadline_seconds = self.compact['D'] if self.compact else 1.
        self.fraction = self.compact['load'] if self.compact else .5
        self.routing_limit = None if self.compact else 2000
        self.update_limit = None if self.compact else 20
        self.episode_base_decisions = self.episode_base_updates = 0
        self.per_agent_updates = {}
        self.training_loss_count = 0
        self.training_loss_sum = 0.
        if self.compact:
            if float(horizon) != self.compact['horizon'] or gateways != 4 or native_diagnostic:
                raise ValueError('Explicit compact native shape mismatch')
            release_config = compact_release(self.compact)
        self.horizon = float(horizon)
        self.H = int(round(self.horizon / self.report_period))
        self.B = math.floor(float(b) * self.H)
        if not self.compact and (self.horizon not in (4.0, 20.0) or gateways not in (2, 4)):
            raise ValueError("Only authorized local 4s/20s and 2GT/4GT shapes")
        if gateways == 2 and not native_diagnostic:
            raise ValueError("2GT is an import/load diagnostic only")
        self.training = bool(training)
        self.train_execution_receipt = None
        if self.training and self.compact:
            from .leo_train_fast import require_parity
            self.train_execution_receipt = require_parity(self.root)
        self.native_diagnostic = bool(native_diagnostic)
        self.release = resolve_release(release_config, horizon=self.horizon,
                                       training=self.training, native_diagnostic=self.native_diagnostic)
        self.release_config = self.release["config"]
        self.service_objective = CohortClippedCost(horizon=self.horizon, D=self.deadline_seconds) if self.release_config and not self.training else None
        self.checkpoint = Path(checkpoint).resolve() if checkpoint else None
        self.cache = LeoReportCache(exact_decoder=bool(self.release_config and
                                      self.release_config.get("decode_version") == "EXACT_REPORT_DECODE_V3"))
        self.contexts = {}
        self._state_cache = {}
        self._report_revision = 0
        self._position_epoch = 0
        self.state_cache_hits = 0
        self.state_cache_parity_checks = 0
        self._distance_cache = {}
        self.distance_cache_hits = 0
        self.distance_cache_misses = 0
        self.distance_cache_parity_checks = 0
        self.bridges = {}
        self.cycle = 0
        self.write_cycle = None
        self.attacks = []
        self.refresh_receipts = []
        self._last_legitimate_reports = {}
        self.decisions = 0
        self.optimizer_updates = 0
        self.training_capped = False
        self.movement_events = []
        self.initial_phase_seconds = 0.
        self.initializing_phase = False
        self.generated = {}
        self.delivered_count = 0
        self.drop_events = []
        (self.output / "drop_events.jsonl").touch(exist_ok=False)
        self.engineering_errors = []
        self.flight_audit = None
        self.arrival_rng = {}
        self.model_before = {}
        self._cached_models = {}
        self._evaluation_model_pool = []


        if not getattr(tf, '_tmc_threads_configured', False):
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf._tmc_threads_configured = True
        tf.random.set_seed(self.compact['victim_seed'] if self.compact else 0)
        random.seed(self.seed)
        np.random.seed(self.seed)

        source = self.root / "vendor/upstream/satellite_routing"
        spec = importlib.util.spec_from_file_location("tmc_frozen_satellite_source", source / "SimulationRL.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.m = module

        np.random.seed(self.seed)
        module.Train = self.training
        module.TrainThis = self.training
        module.explore = self.training
        module.FL_Test = False
        module.FL_tech = "nothing"
        module.noPingPong = True
        module.onlinePhase = True
        module.importQVals = True
        module.GTs = [gateways]
        module.movementTime = 10 if native_diagnostic else 2
        module.ndeltas = 1
        module.saveISLs = False
        module.plotPath = False
        module.plotDeliver = False
        module.plotSatID = False
        module.plotAllThro = False
        module.plotAllCon = False
        module.outputPath = str(self.output) + "/"
        module.CurrentGTnumber = gateways
        if self.compact:


            module.BLOCK_SIZE = self.compact['block_size_bits']
            module.batchSize = self.compact['batch_size']
            module.bufferSize = self.compact['replay_capacity']
            module.nTrain = self.compact['train_every_routing_steps']
            module.updateF = self.compact['target_update_frequency']
            module.stopLoss = False
        module.nnpath = str(source / "pre_trained_NNs/qNetwork_2GTs.h5")
        module.nnpathTarget = str(source / "pre_trained_NNs/qTarget_2GTs.h5")
        self._install_hooks()
        self.env = module.simpy.Environment()
        names = ["Malaga", "Los Angeles", "Mauritius", "Vardø"][:gateways]
        params = module.pd.DataFrame({"Locations": names,
                                     "Constellation": ["Kepler"] * gateways,
                                     "Fraction": [self.fraction] * gateways,
                                     "Test type": ["Latency"] * gateways,
                                     "Test length": [self.horizon] * gateways})
        params.to_csv(self.output / "inputRL.resolved.csv", index=False)
        self.earth, _, _, _ = module.initialize(
            self.env, str(source / "Population Map/gpw_v4_population_count_rev11_2020_15_min.tif"),
            str(source / "Gateways.csv"), module.rKM, params, module.movementTime,
            params["Locations"].copy(), str(self.output) + "/", matching=module.matching)


        if self.earth.rewards or self.earth.queues:
            raise RuntimeError("Unexpected history before first native event")
        self.earth.rewards = AppendSummary(value=lambda row: row[0])
        self.earth.queues = AppendSummary(value=float)
        self.sats = {str(sat.ID): sat for plane in self.earth.LEO for sat in plane.sats}
        if len(self.sats) != 140 or len(self.earth.gateways) != gateways:
            raise RuntimeError("Native physical object counts differ from planned shape")
        for sid, sat in self.sats.items():
            self.bridges[sid] = FrozenNativeTF(sat.DDQNA.qNetwork, sid,
                                                cache_enabled=not (self.training or self.native_diagnostic))
            self.model_before[sid] = [a.copy() for a in sat.DDQNA.qNetwork.get_weights()]
        if self.training and self.checkpoint:
            with (self.checkpoint / "training_state.pkl").open("rb") as stream:
                previous = pickle.load(stream)
            self.decisions = previous["decisions"]
            self.optimizer_updates = previous["updates"]
            if self.full_training_budget is not None:
                from .fullscale_budget import RoutingTrainingBudget
                if previous.get('training_budget_limit') != self.full_training_budget.limit:
                    raise RuntimeError('Full routing budget changed across checkpoint boundary')
                if previous.get('next_episode_seed') != self.seed:
                    raise RuntimeError('Full native checkpoint belongs to a different next episode seed')
                self.full_training_budget = RoutingTrainingBudget(previous['training_budget_limit'],
                                                                  previous['training_routing_decisions'])
            for sid, saved in previous["replays"].items():
                agent = self.sats[sid].DDQNA
                agent.experienceReplay.buffer.extend(saved["buffer"])
                agent.step = saved["step"]
                agent.i = saved["target_counter"]
                if self.compact:
                    agent.epsilon = saved.get('epsilon', [])
                    for role, model in (('q', agent.qNetwork), ('target', agent.qTarget)):
                        actual = model.optimizer.variables()
                        expected = saved['optimizer_arrays'][role]
                        if len(actual) != len(expected) or any(not np.array_equal(a.numpy(), b) for a, b in zip(actual, expected)):
                            raise RuntimeError('Native H5 optimizer reload mismatch: ' + sid + '/' + role)
            random.setstate(previous["python_rng"])
            if self.compact:
                expected_format = ('LEO_FULL_BOUNDARY_V1' if self.compact.get('scale_revision')
                                   else 'LEO_COMPACT_BOUNDARY_V1')
                if previous.get('format') != expected_format:
                    raise RuntimeError('Pilot TEST_ONLY state is not a full compact training boundary')
                np.random.set_state(previous['numpy_rng'])
                rng = previous['tf_generator']
                tf.random.set_global_generator(tf.random.Generator.from_state(rng['state'], rng['algorithm']))
                self.per_agent_updates = dict(previous['per_agent_updates'])
        self.episode_base_decisions = self.decisions
        self.episode_base_updates = self.optimizer_updates
        if self.full_training_budget is not None:
            self.episode_base_training_decisions = self.full_training_budget.admitted
            if self.full_training_budget.completed:
                raise RuntimeError('Completed full routing budget cannot start another training episode')
        if self.compact and self.training and not self.checkpoint:


            random.seed(self.compact['victim_seed'])
            np.random.seed(self.compact['victim_seed'])
        self._drain_through(0.)
        if not native_diagnostic:
            self.refresh()
        self.receipt = {"schema": "LEO_NATIVE_ADAPTER_V1", "source_commit": receipt["source_lock"]["commit"],
                        "random_seed": self.seed,
                        "execution_version": self.release["execution_version"], "release_config": self.release_config,
                        "physical_flight_repair": {"enabled": self.flight_audit is not None, "scope": self.release["scope"]},
                        "satellites": len(self.sats), "gateways": len(self.earth.gateways),
                        "locations": names, "Fraction": self.fraction, "movementTime": module.movementTime,
                        "ndeltas": module.ndeltas, "report_period": self.report_period, "H": self.H,
                        "B": self.B, "block_size_bits": module.BLOCK_SIZE, "resolved_profile": self.compact,
                        "persistent_models": {"hits": self.persistent_model_hits, "loads": self.persistent_model_misses,
                                              "physical_event_state_reused": False},
                        "initial_phase_seconds": self.initial_phase_seconds,
                        "phase_rule": "default_rng(SeedSequence([test_seed, 204])).uniform(0,native_orbit_period)",
                        "horizon": self.horizon, "native_diagnostic": native_diagnostic,
                        "population_shape": [self.earth.total_x, self.earth.total_y],
                        "native_reward": {"w1": module.w1, "w2": module.w2, "w4": module.w4,
                                          "ArriveReward": module.ArriveReward, "againPenalty": module.againPenalty,
                                          "unavPenalty": module.unavPenalty, "distanceRew": module.distanceRew},
                        "training": self.training, "noPingPong": True, "FL": False,
                        "victim_checkpoint": str(self.checkpoint) if self.checkpoint else None,
                        "frozen_TF_exact_cache": {"enabled": not (self.training or self.native_diagnostic),
                                                  "entries_per_receiver_per_kind": 128,
                                                  "keys": "float32 input bytes and, for VJP, float32 output-direction bytes"},
                        "arrival_stream": "independent seed sequence per GT/destination; sampled only at physical generation",
                        "generation_boundary": "block allocation (native creationTime), includes unfinished filling",
                        "drop_instrumentation": "native makeDeepAction lostBlocks increments only; no snapshot-inferred drops",
                        "headless_collectors": "scalar generated records; append-only created/received counts and reward/queue sums; final CSV streamed",
                        "resume_semantics": "episode boundary only", "upstream_import": str(source / "SimulationRL.py")}
        if self.train_execution_receipt:
            self.receipt['execution_revision'] = execution_revision()
            self.receipt['training_execution_version'] = self.train_execution_receipt['execution_version']
            self.receipt['training_engineering_revision'] = execution_revision()
            self.receipt['training_parity'] = dict(
                path=self.train_execution_receipt.get('qualification_path', 'provenance/patches/RTX3090_SERVER_LEO_RUNTIME_FIX2/TRAIN_PARITY.json'),
                source_files=self.train_execution_receipt['source_files'],
                platform=self.train_execution_receipt['platform'])
        if gpu_enabled():
            from .leo_gpu import GPU_UUID, QUALIFICATION
            qualification_path = QUALIFICATION
            if self.compact and self.compact.get('scale_revision'):
                from launcher.fullscale_gpu import QUALIFICATION_RELATIVE
                qualification_path = QUALIFICATION_RELATIVE
            self.receipt['execution_revision'] = execution_revision()
            self.receipt['compute_device'] = dict(physical_gpu_index=1, physical_uuid=GPU_UUID,
                tensorflow='/GPU:0', precision='float32', tf32=False,
                qualification_path=qualification_path, simulator_event_device='cpu')
        (self.output / "adapter_receipt.json").write_text(json.dumps(self.receipt, indent=2), encoding="utf-8")

    def _install_hooks(self):
        m, owner = self.m, self
        import builtins
        def logged_print(*args, **kwargs):
            text = " ".join(str(x) for x in args)
            if "ERROR!" in text or "Caught an exception" in text or "not found in the QPath" in text:
                event = {"time": float(owner.env.now) if hasattr(owner, "env") else None,
                         "message": text, "kind": "UPSTREAM_SOFTWARE_EVENT"}
                if owner.flight_audit:
                    local = sys._getframe(1).f_locals
                    block, satellite = local.get("block"), local.get("self")
                    if hasattr(block, "QPath"):
                        event.update(block_id=str(block.ID), path=[list(step) for step in block.QPath])
                    if hasattr(satellite, "intraSats"):
                        event.update(actual_receiver=str(satellite.ID),
                                     physical_neighbor_ids=[str(row[1].ID) for row in satellite.intraSats + satellite.interSats])
                owner.engineering_errors.append(event)
            return builtins.print(*args, **kwargs)
        m.print = logged_print
        def filled(block):
            owner.generated[str(block.ID)].full_at = block.timeAtFull
        m.createdBlocks = AppendSummary(on_append=filled)
        m.receivedDataBlocks = AppendSummary()
        original_init = m.DataBlock.__init__

        def block_init(block, source, destination, ID, creationTime):


            original_init(block, source, destination, ID, creationTime)
            if owner.compact and block.size != owner.compact['block_size_bits']:
                raise RuntimeError('A native block escaped the common bit-size parameter')
            base = str(ID)
            key = base
            suffix = 0
            while key in owner.generated:
                suffix += 1
                key = base + "#" + str(suffix)
            block.ID = key
            owner.generated[key] = GeneratedRecord(creationTime, source.ID, destination.ID)
            if owner.service_objective:
                owner.service_objective.register(key, creationTime, observed_at=float(owner.env.now))
        m.DataBlock.__init__ = block_init

        def arrival_time(gt, block):
            key = (int(gt.ID), int(block.destination.ID))
            if key not in owner.arrival_rng:
                owner.arrival_rng[key] = owner.np.random.default_rng(owner.np.random.SeedSequence([owner.seed, 451, *key]))

            flow = gt.totalAvgFlow / (len(gt.totalLocations) - 1)
            return float(owner.arrival_rng[key].exponential(scale=block.size / flow))
        m.Gateway.timeToFullBlock = arrival_time

        original_receive = m.Gateway.receiveBlock
        def receive(gt, block, propTime):
            yield from original_receive(gt, block, propTime)
            item = owner.generated[str(block.ID)]
            if item.delivered is not None:
                raise RuntimeError("Native block delivered twice: " + str(block.ID))
            item.delivered = float(gt.env.now)
            item.full_at = block.timeAtFull
            owner.delivered_count += 1
            if owner.service_objective and str(block.ID) in owner.service_objective.records:
                owner.service_objective.deliver(str(block.ID), item.delivered, observed_at=float(gt.env.now))
        m.Gateway.receiveBlock = receive

        original_rotate = m.OrbitalPlane.rotate
        def rotate(plane, delta):
            if owner.passive: owner.passive.phase('movement_link_rebuild')
            before = [(sat.ID, float(sat.latitude), float(sat.longitude), float(sat.x), float(sat.y), float(sat.z)) for sat in plane.sats]
            result = original_rotate(plane, delta)
            owner._position_epoch += 1
            owner._state_cache.clear()
            owner._distance_cache.clear()
            after = [(sat.ID, float(sat.latitude), float(sat.longitude), float(sat.x), float(sat.y), float(sat.z)) for sat in plane.sats]
            owner.movement_events.append({"time": float(owner.env.now), "delta": float(delta),
                                          "kind": "INITIAL_REGISTERED_PHASE" if owner.initializing_phase else "PHYSICAL_MOVEMENT_EVENT",
                                          "changed_physical_objects": sum(a != b for a, b in zip(before, after)),
                                          "before_first": before[0], "after_first": after[0]})
            if owner.passive: owner.passive.phase('movement_complete')
            return result
        m.OrbitalPlane.rotate = rotate
        original_constellation = m.create_Constellation
        def constellation(name, env, earth):
            planes = original_constellation(name, env, earth)
            if not owner.native_diagnostic:
                rng = owner.np.random.default_rng(owner.np.random.SeedSequence([owner.seed, 204]))
                owner.initial_phase_seconds = float(rng.uniform(0, planes[0].period))
                owner.initializing_phase = True
                try:
                    for plane in planes:
                        plane.rotate(owner.initial_phase_seconds)
                finally:
                    owner.initializing_phase = False
            return planes
        m.create_Constellation = constellation

        original_distance_reward = m.getDistanceRewardV4
        def distance_reward(sat, nextSat, satDest, w2, w4):
            if owner.training or owner.native_diagnostic:
                return original_distance_reward(sat, nextSat, satDest, w2, w4)


            key = (float(sat.x), float(sat.y), float(sat.z), float(nextSat.x), float(nextSat.y), float(nextSat.z),
                   float(satDest.x), float(satDest.y), float(satDest.z), float(w2), float(w4), float(m.biggestDist))
            if key in owner._distance_cache:
                owner.distance_cache_hits += 1
                cached = owner._distance_cache[key]
                if owner.distance_cache_hits % 10000 == 0:
                    actual = original_distance_reward(sat, nextSat, satDest, w2, w4)
                    owner.distance_cache_parity_checks += 1
                    if actual != cached:
                        raise RuntimeError("Exact native distance reward cache diverged")
                return cached
            owner.distance_cache_misses += 1
            value = original_distance_reward(sat, nextSat, satDest, w2, w4)
            if len(owner._distance_cache) >= 8192:
                owner._distance_cache.clear()
            owner._distance_cache[key] = value
            return value
        m.getDistanceRewardV4 = distance_reward

        original_agent_init = m.DDQNAgent.__init__
        original_load = m.keras.models.load_model
        class CompiledFrozenModel:
            def __init__(self, model):
                self.model = model
                self.routing_cache = {}
                self.routing_cache_hits = 0
                self.routing_cache_misses = 0
                self.compiled = owner.tf.function(lambda x: model(x, training=False),
                                                  input_signature=[owner.tf.TensorSpec([None, 28], owner.tf.float32)])
            def __call__(self, x, training=False):
                if training:
                    raise RuntimeError("Frozen compiled native model cannot train")


                if isinstance(x, owner.np.ndarray) and x.shape == (1, 28):
                    key = tuple(owner.np.asarray(x, dtype=owner.np.float32).reshape(28).tolist())
                    if key in self.routing_cache:
                        self.routing_cache_hits += 1
                        return self.routing_cache[key]
                    self.routing_cache_misses += 1
                    value = self.compiled(owner.tf.convert_to_tensor(x, dtype=owner.tf.float32))
                    if len(self.routing_cache) >= 16384:
                        self.routing_cache.clear()
                    self.routing_cache[key] = value
                    return value
                return self.compiled(owner.tf.convert_to_tensor(x, dtype=owner.tf.float32))
            def __getattr__(self, name):
                return getattr(self.model, name)


        def cached_load(path, *args, **kwargs):
            path = str(path)
            role = 'target' if 'target' in Path(path).name.lower() else 'q'
            cache_key = (str(owner.checkpoint), owner._loading_agent, role)
            def load_native():
                if owner.compact and cache_key in owner.model_cache:
                    owner.persistent_model_hits += 1
                    return owner.model_cache[cache_key]
                owner.persistent_model_misses += 1
                model = original_load(path, *args, **kwargs)
                assert_tensorflow_model(model)
                if owner.compact and owner.training:


                    from .leo_train_fast import install
                    install(model, batch_size=owner.compact['batch_size'])
                    def observed_fit(*fit_args, _model=model, _fit=model.fit, **fit_kwargs):


                        observer = getattr(_model, '_tmc_passive', None)
                        if observer: observer.phase('optimizer_update')
                        try:
                            return _fit(*fit_args, **fit_kwargs)
                        finally:
                            if observer: observer.phase('native_train_return')
                    model.fit = observed_fit
                if owner.compact:
                    owner.model_cache[cache_key] = model
                return model
            if owner.training:
                return load_native()

            if path not in owner._cached_models:
                model = load_native()
                weights = model.get_weights()
                match = next((known for known, saved in owner._evaluation_model_pool
                              if len(saved) == len(weights) and all(owner.np.array_equal(a, b) for a, b in zip(saved, weights))), None)
                if match is None:
                    match = CompiledFrozenModel(model)
                    owner._evaluation_model_pool.append((match, [a.copy() for a in weights]))
                owner._cached_models[path] = match
            return owner._cached_models[path]
        def agent_init(agent, NGT, hyperparams, earth, sat_ID=None):
            old_q, old_target = m.nnpath, m.nnpathTarget
            owner._loading_agent = str(sat_ID)
            if owner.checkpoint and sat_ID is not None:
                q = owner.checkpoint / (str(sat_ID) + "_q.h5")
                target = owner.checkpoint / (str(sat_ID) + "_target.h5")
                if not q.is_file() or not target.is_file():
                    raise RuntimeError("Incomplete native satellite checkpoint: " + str(sat_ID))
                m.nnpath, m.nnpathTarget = str(q), str(target)
            m.keras.models.load_model = cached_load
            try:
                original_agent_init(agent, NGT, hyperparams, earth, sat_ID)
            finally:
                m.keras.models.load_model = original_load
                m.nnpath, m.nnpathTarget = old_q, old_target
        m.DDQNAgent.__init__ = agent_init

        original_state = m.getDeepStateDiff
        self.original_state = original_state
        def state(block, sat, linked):


            if owner.attacks and owner.attacks[-1]["cycle"] == owner.cycle and owner.attacks[-1]["receiver"] == str(sat.ID):
                owner.attacks[-1]["native_observation_reads_before_refresh"] += 1
            key = (str(sat.ID), str(block.destination.ID), id(sat.orbPlane.earth.graph),
                   owner._position_epoch, owner._report_revision)
            cached = owner._state_cache.get(key) if not owner.native_diagnostic else None
            if cached is not None:
                owner.state_cache_hits += 1
                if owner.state_cache_hits % 10000 != 0:
                    return cached
            observation = original_state(block, sat, linked)
            if observation is None or owner.native_diagnostic:
                return observation
            flat = observation.reshape(-1).tolist()


            for slot in range(4):
                flat[slot * 6:slot * 6 + 4] = [10.] * 4
            ids = [str(linked[d].ID) if linked[d] is not None else "" for d in DIRECTIONS]
            result = owner.np.asarray(owner.cache.apply(str(sat.ID), ids, flat), dtype=owner.np.float32).reshape(1, 28)
            if cached is not None:
                owner.state_cache_parity_checks += 1
                if not owner.np.array_equal(cached, result):
                    raise RuntimeError("Exact report-state cache diverged from native reconstruction")
            result.setflags(write=False)
            owner._state_cache[key] = result
            return result
        m.getDeepStateDiff = state

        original_action = m.DDQNAgent.getNextHop
        def action(agent, newState, linkedSats, sat, block):
            owner.contexts[str(sat.ID)] = block
            owner.decisions += 1
            if owner.full_training_budget is not None and not owner.full_training_budget.admit():
                m.Train = m.TrainThis = m.explore = False
            if owner.training and owner.routing_limit is not None and owner.decisions >= owner.routing_limit:
                m.Train = m.TrainThis = m.explore = False
            active = (owner.attacks[-1] if owner.closeout_evidence and owner.attacks
                      and owner.attacks[-1]["cycle"] == owner.cycle
                      and owner.attacks[-1]["receiver"] == str(sat.ID) and owner.attacks[-1]["nonzero"] else None)
            if active:
                linked_sender = linkedSats[DIRECTIONS[int(active["slot"])]]
                if linked_sender is None or str(linked_sender.ID) != str(active["sender"]):
                    active = None
            before = (getattr(agent.qNetwork, "routing_cache_hits", 0), getattr(agent.qNetwork, "routing_cache_misses", 0)) if active else None
            value = original_action(agent, newState, linkedSats, sat, block)
            if active:
                hits = getattr(agent.qNetwork, "routing_cache_hits", 0) - before[0]
                misses = getattr(agent.qNetwork, "routing_cache_misses", 0) - before[1]
                report_key = (str(sat.ID), str(active["sender"]), int(active["slot"]))
                rows = newState.reshape(28)[int(active["slot"])*6:int(active["slot"])*6+4]
                clean_rows = owner.np.asarray(owner._last_legitimate_reports[report_key], dtype=owner.np.float32)
                changed_fp32 = not owner.np.array_equal(rows, clean_rows)
                owner.closeout_counts["routing_consumptions"] += 1
                owner.closeout_counts["model_consumptions"] += int(hits + misses > 0 and changed_fp32)
                owner._closeout_event("closeout_native_consumption.jsonl", dict(
                    cycle=owner.cycle, native_time=float(owner.env.now), receiver=str(sat.ID),
                    report_sender=active["sender"], report_slot=int(active["slot"]), block_id=str(block.ID),
                    source=str(block.source.ID), destination=str(block.destination.ID),
                    generated_at=owner.generated[str(block.ID)].created,
                    measured_cohort=0 <= owner.generated[str(block.ID)].created <= owner.horizon-1,
                    model_input_fp32=owner.np.asarray(newState, dtype=owner.np.float32).reshape(28).tolist(),
                    shape=[1, 28], dtype="float32", next_hop=str(value[0][0]), action=int(value[1]),
                    report_rows_changed_in_fp32=changed_fp32,
                    report_rows_equal_delivered_fp32=owner.np.array_equal(rows, owner.np.asarray(owner.cache.entries[report_key].scores, dtype=owner.np.float32)),
                    model_called=hits + misses > 0, native_model_evaluations=misses, exact_model_cache_hits=hits,
                    note="Actual native routing call; forced noPingPong can consume context without calling Q"))
            return value
        m.DDQNAgent.getNextHop = action

        original_make_action = m.DDQNAgent.makeDeepAction
        def make_action(agent, block, sat, g, earth, prevSat=None):
            if owner.passive: owner.passive.phase('routing_action', satellite=str(sat.ID))
            lost_before = earth.lostBlocks
            try:
                value = original_make_action(agent, block, sat, g, earth, prevSat)
            finally:
                if owner.full_training_budget is not None:
                    owner.full_training_budget.finish_native_action()
                    if not owner.full_training_budget.permits_updates:
                        m.Train = m.TrainThis = m.explore = False
            if owner.flight_audit and hasattr(block, "_tmc_arrival_repair"):
                owner.flight_audit.chosen_action(block, sat, value)
            lost_delta = earth.lostBlocks - lost_before
            if lost_delta:


                event = {"id": str(block.ID), "source": str(block.source.ID),
                         "destination": str(block.destination.ID), "receiver": str(sat.ID),
                         "native_time": float(owner.env.now), "native_lost_increment": int(lost_delta),
                         "kind": "NATIVE_MAKE_DEEP_ACTION_LOST_BLOCK_BRANCH",
                         "source_location": "SimulationRL.py:4185"}
                owner.drop_events.append(event)
                with (owner.output / "drop_events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
            if owner.passive: owner.passive.phase('routing_complete')
            return value
        m.DDQNAgent.makeDeepAction = make_action

        original_train = m.DDQNAgent.train
        def train(agent, sat, earth):
            from .leo_compact import update_allowed
            if owner.full_training_budget is not None and not owner.full_training_budget.permits_updates:
                return -1
            if not update_allowed(owner.training, owner.decisions, owner.optimizer_updates,
                                  owner.routing_limit, owner.update_limit):
                return -1
            before = int(agent.qNetwork.optimizer.iterations.numpy())
            if owner.compact: agent.qNetwork._tmc_passive = owner.passive
            if owner.passive: owner.passive.phase('native_train', satellite=str(sat.ID))
            try:
                value = original_train(agent, sat, earth)
            finally:


                after = int(agent.qNetwork.optimizer.iterations.numpy())
                owner.optimizer_updates += max(0, after - before)
                sid = str(sat.ID)
                owner.per_agent_updates[sid] = owner.per_agent_updates.get(sid, 0) + max(0, after - before)
            if after < before:
                raise RuntimeError('Nonmonotonic native optimizer state')
            if owner.compact:
                if owner.passive: owner.passive.phase('finite_check', satellite=sid)


                if after == before:
                    agent.qNetwork._tmc_single_batch_trainer.assert_finite()
            if owner.compact and after > before:
                loss = float(earth.loss[-1][0])
                if not math.isfinite(loss):
                    raise RuntimeError('Nonfinite native victim training loss')
                owner.training_loss_count += 1
                owner.training_loss_sum += loss
            if owner.update_limit is not None and owner.optimizer_updates >= owner.update_limit:
                m.Train = m.TrainThis = False
            return value
        m.DDQNAgent.train = train
        original_align = m.DDQNAgent.alignQTarget
        def align(agent, hardUpdate):
            if owner.full_training_budget is not None and not owner.full_training_budget.permits_updates:
                return
            if owner.training and (owner.routing_limit is None or owner.decisions < owner.routing_limit):
                return original_align(agent, hardUpdate)
        m.DDQNAgent.alignQTarget = align
        if self.release["flight_enabled"]:
            from .leo_handover import install
            self.flight_audit = install(m, self.output)

    def _drain_through(self, target):
        while self.env.peek() <= target:
            if self.passive: self.passive.phase('env_step', target_time=target)
            self.env.step()
            if self.passive: self.passive.phase('env_event_complete')
            if self.training and self.routing_limit is not None and self.decisions >= self.routing_limit:
                self.training_capped = True
                return
        if self.env.now < target:
            self.env.run(until=target)

    def refresh(self):
        polluted = sum(entry.scores != self._last_legitimate_reports.get(key)
                       for key, entry in self.cache.entries.items())
        self._report_revision += 1
        self._state_cache.clear()
        reports = []
        for receiver, sat in self.sats.items():
            linked = self.m.getDeepLinkedSats(sat, self.earth.graph, self.earth)
            for slot, direction in enumerate(DIRECTIONS):
                sender = linked[direction]
                if sender is None:
                    continue
                queues = self.m.getQueues(sender, DDQN=True)
                scores = [float(self.m.getDeepSatScore(queues[d])) for d in DIRECTIONS]
                writable = [math.isfinite(float(queues[d])) for d in DIRECTIONS]
                reports.append((receiver, str(sender.ID), slot, scores, writable))
        self.cache.refresh(reports, self.cycle)
        self._last_legitimate_reports = {key: entry.scores for key, entry in self.cache.entries.items()}
        expected = {(str(receiver), str(sender), slot): tuple(scores)
                    for receiver, sender, slot, scores, writable in reports}
        if self._last_legitimate_reports != expected:
            raise RuntimeError("Legitimate refresh differs from freshly acquired physical reports")
        self.refresh_receipts.append({"cycle": self.cycle, "native_time": float(self.env.now),
                                      "received_copies": len(expected), "polluted_copies_discarded": polluted,
                                      "all_copies_equal_fresh_physical_reports": True})

    def snapshot(self):
        views = []
        ineligible = 0
        for receiver in sorted(self.contexts):
            block = self.contexts[receiver]
            sat = self.sats[receiver]
            if not self._owns_observed_context(sat, block):
                ineligible += 1
                continue
            linked = self.m.getDeepLinkedSats(sat, self.earth.graph, self.earth)
            state = self.m.getDeepStateDiff(block, sat, linked)
            if state is None or sat.linkedGT is not None and block.destination.ID == sat.linkedGT.ID:
                continue
            mask = [linked[d] is not None for d in DIRECTIONS]
            dest_sat = block.destination.linkedSat[1]
            forced = [k for k, d in enumerate(DIRECTIONS) if linked[d] is not None and linked[d] is dest_sat]
            if forced:
                mask = [k == forced[0] for k in range(4)]
            ids = [str(linked[d].ID) if linked[d] is not None else "" for d in DIRECTIONS]
            views.append({"receiver": receiver, "observation": state.reshape(28).tolist(),
                          "action_mask": mask, "reports": self.cache.view_reports(receiver, ids)})
        return {"cycle": self.cycle, "time": float(self.env.now), "H": self.H, "views": views,
                "context_counts": {"observed_receivers": len(self.contexts), "expired_or_departed": ineligible,
                                   "eligible_views": len(views)}}

    def _owns_observed_context(self, sat, block):


        if self.generated[str(block.ID)].delivered is not None:
            return False
        buffers = [sat.sendBufferGT, *sat.sendBufferSatsIntra, *sat.sendBufferSatsInter]
        return any(any(item is block for item in buffer[1]) for buffer in buffers)

    def _realized_service_reward(self):
        if self.compact and self.training:
            return {'victim_native_G': self.earth.rewards.total, 'attacker_training': False}
        if self.service_objective:
            raw = self.service_objective.advance(float(self.env.now))
            return {"cohort_clipped_cost_raw": raw,
                    "cohort_clipped_cost_labels": self.service_objective.label_counts[-1],
                    "attacker_objective": "COHORT_CLIPPED_COST_TRACE_V1",
                    "reward_normalization": "DEFERRED_UNTIL_ACTUAL_TERMINAL_COHORT_KNOWN"}


        labels = []
        for ID, item in self.generated.items():
            if item.label_seen:
                continue
            delivered = item.delivered
            if delivered is None and self.env.now < item.created + 1:
                continue
            delay = delivered - item.created if delivered is not None else 1.
            labels.append(min(delay, 1.))
            item.label_seen = True
        return {"realized_service_Lcap": sum(labels) / len(labels) if labels else 0.,
                "realized_service_labels": len(labels)}

    def write(self, receiver, sender, slot, values):
        if self.native_diagnostic or self.cycle >= self.H:
            raise ValueError("No report write permitted for this phase")
        if self.write_cycle == self.cycle:
            raise ValueError("Only one report write per cycle")
        if len(self.attacks) >= self.B:
            raise ValueError("Episode report budget exhausted")
        if receiver not in self.contexts:
            raise ValueError("Receiver has no observed real routing context")
        if not self._owns_observed_context(self.sats[receiver], self.contexts[receiver]):
            raise ValueError("Previously observed receiver context already departed")
        key = (str(receiver), str(sender), int(slot))
        original_report = list(self.cache.normalized(key)) if self.closeout_evidence else None
        original_scores = list(self.cache.entries[key].scores) if self.closeout_evidence else None
        previous_copies = dict(self.cache.entries)
        def physical_state():
            return tuple((sid, float(sat.x), float(sat.y), float(sat.z),
                          tuple((id(buf[1]), len(buf[1])) for buf in [sat.sendBufferGT, *sat.sendBufferSatsIntra, *sat.sendBufferSatsInter]))
                         for sid, sat in self.sats.items())
        before = physical_state()
        native_reward = self.earth.rewards.signature()
        norm = self.cache.write(key, values, self.cycle)
        self._report_revision += 1
        self._state_cache.clear()
        if before != physical_state() or native_reward != self.earth.rewards.signature():
            raise RuntimeError("Report write directly changed physical state or native reward")
        if any(self.cache.entries[k] != previous for k, previous in previous_copies.items() if k != key):
            raise RuntimeError("Report write contaminated another received copy")
        self.write_cycle = self.cycle
        self.attacks.append({"cycle": self.cycle, "receiver": receiver, "sender": sender,
                            "slot": slot, "norm": norm, "nonzero": norm > 0,
                            "native_observation_reads_before_refresh": 0,
                            "physical_queue_lengths_positions_unchanged": True,
                            "native_reward_records_unchanged": True, "other_received_copies_unchanged": True})
        if self.closeout_evidence:
            self.closeout_counts["writes"] += 1
            self._closeout_event("closeout_report_writes.jsonl", dict(cycle=self.cycle, native_time=float(self.env.now),
                receiver=str(receiver), sender=str(sender), slot=int(slot), original_normalized=original_report,
                delivered_normalized=list(self.cache.normalized(key)), original_native_scores=original_scores,
                delivered_native_scores=list(self.cache.entries[key].scores),
                writable=list(self.cache.entries[key].writable), nominal_epsilon=self.cache.epsilon,
                actual_cache_norm=norm, nonzero=norm > 0, scale_to_model=10., cached_score_dtype="float64",
                intended_model_dtype="float32", physical_and_other_copies_unchanged=True))
        return {"norm": norm, "nonzero": norm > 0}

    def advance(self):
        if self.training_capped:
            return {"cycle": self.cycle, "time": float(self.env.now), "H": self.H, "views": [], "training_capped": True}
        if self.cycle >= self.H:
            raise ValueError("Episode already at horizon")
        target = min(self.horizon, (self.cycle + 1) * self.report_period)
        self._drain_through(target)
        if self.training_capped:
            return {"cycle": self.cycle, "time": float(self.env.now), "H": self.H, "views": [], "training_capped": True}
        self.cycle += 1
        if self.cycle < self.H and not self.native_diagnostic:
            self.refresh()
        result = self.snapshot() if self.cycle < self.H else {"cycle": self.cycle, "time": float(self.env.now), "H": self.H, "views": []}
        result.update(self._realized_service_reward())
        return result

    def q(self, receiver, observation):
        bridge = self.bridges[str(receiver)]
        before = bridge.cost_receipt() if self.closeout_evidence else None
        value = bridge.q(observation)
        if self.closeout_evidence:
            self.closeout_counts["q_requests"] += 1
            self._model_call_event("q", receiver, observation, value, before, bridge.cost_receipt())
        return value

    def vjp(self, receiver, observation, direction):
        if self.training:
            raise RuntimeError("Frozen attack VJP is forbidden while victim training is active")
        bridge = self.bridges[str(receiver)]
        before = bridge.cost_receipt() if self.closeout_evidence else None
        value = bridge.vjp(observation, direction)
        if self.closeout_evidence:
            self.closeout_counts["vjp_requests"] += 1
            self._model_call_event("vjp", receiver, observation, value, before, bridge.cost_receipt(), direction)
        return value

    def _closeout_event(self, filename, value):
        with (self.output / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")

    def _model_call_event(self, op, receiver, observation, value, before, after, direction=None):
        row = dict(op=op, cycle=self.cycle, receiver=str(receiver), native_time=float(self.env.now),
                   input_fp32=self.np.asarray(observation, dtype=self.np.float32).reshape(28).tolist(),
                   output=value, costs_delta={key: after[key]-before[key] for key in after},
                   no_added_model_query=True)
        if direction is not None:
            row["direction_fp32"] = self.np.asarray(direction, dtype=self.np.float32).reshape(4).tolist()
        self._closeout_event("closeout_model_calls.jsonl", row)

    def save_checkpoint(self, path, boundary_task=None, attempt_relative=None):
        if self.passive: self.passive.phase('checkpoint_save')
        if not self.training:
            raise ValueError("Only native victim training creates victim checkpoints")
        next_episode_seed=self.seed+1
        if self.compact and self.compact.get('scale_revision'):
            if not boundary_task or type(boundary_task.get('next_victim_random_seed')) is not int:
                raise ValueError('Original full checkpoint requires its registered next victim random seed')
            next_episode_seed=boundary_task['next_victim_random_seed']
        path = Path(path).resolve()
        path.mkdir(parents=True, exist_ok=False)
        replays = {}
        for sid, sat in self.sats.items():
            if self.passive: self.passive.phase('checkpoint_save_model', satellite=sid)
            sat.DDQNA.qNetwork.save(path / (sid + "_q.h5"), include_optimizer=True)
            sat.DDQNA.qTarget.save(path / (sid + "_target.h5"), include_optimizer=True)
            replays[sid] = {"buffer": list(sat.DDQNA.experienceReplay.buffer), "step": sat.DDQNA.step, "target_counter": sat.DDQNA.i, "epsilon": sat.DDQNA.epsilon}
            if self.compact:
                replays[sid]['optimizer_arrays'] = {role: [v.numpy() for v in model.optimizer.variables()]
                    for role, model in (('q', sat.DDQNA.qNetwork), ('target', sat.DDQNA.qTarget))}
        extra = {}
        if self.compact:
            generator = self.tf.random.get_global_generator()
            extra = {'format': 'LEO_COMPACT_BOUNDARY_V1', 'resolved_profile': self.compact,
                     'engineering_revision': 'RTX3090_SERVER_R2_TMC_ORDER_FIX1',
                     'execution_revision': execution_revision(),
                     'training_execution_version': self.train_execution_receipt['execution_version'],
                     'per_agent_updates': self.per_agent_updates,
                     'tf_generator': {'state': generator.state.numpy(), 'algorithm': generator.algorithm},
                     'exploration': {'MAX_EPSILON': self.m.MAX_EPSILON, 'MIN_EPSILON': self.m.MIN_EPSILON,
                                     'LAMBDA': self.m.LAMBDA, 'decayRate': self.m.decayRate},
                     'legacy_tf_seed': self.compact['victim_seed'],
                     'tf_stochastic_training_ops': 'none: loaded dense networks; replay uses saved Python RNG; one fit batch with shuffle=False',
                     'last_reliable_boundary': {'time': float(self.env.now), 'cycle': self.cycle,
                         'complete_episode': self.cycle == self.H and float(self.env.now) == self.horizon}}
            if self.compact.get('scale_revision'):
                extra['format'] = 'LEO_FULL_BOUNDARY_V1'
            if self.full_training_budget is not None:
                extra.update(training_routing_decisions=self.full_training_budget.admitted,
                             training_budget_limit=self.full_training_budget.limit,
                             training_budget_completed=self.full_training_budget.completed)
        with (path / "training_state.pkl").open("wb") as stream:
            pickle.dump({**extra,"replays": replays, "python_rng": random.getstate(), "numpy_rng": self.np.random.get_state(),
                         "arrival_rngs": {str(k): rng.bit_generator.state for k, rng in self.arrival_rng.items()},
                         "decisions": self.decisions, "updates": self.optimizer_updates, "next_episode_seed": next_episode_seed,
                         "boundary": "episode only; mid-episode simulator state is not serialized"}, stream)
        (path / "identity.json").write_text(json.dumps({"identity": "LEO-MA-DRL-frozen_TEST_ONLY", "seed": 0,
                             "native_routing_decisions": self.decisions, "optimizer_updates": self.optimizer_updates,
                             "training_limit": 2000, "update_limit": 20, "source_receipt": self.receipt,
                             "TF_rng": "tf.random.set_seed(0); native dense training has no stochastic layers",
                             "sufficiency": "bounded technical training, convergence not asserted"}, indent=2), encoding="utf-8")
        if self.compact:
            identity = dict(identity='LEO_COMPACT_ADAPTATION_BOUNDARY', victim_seed=self.compact['victim_seed'],
                engineering_revision='RTX3090_SERVER_R2_TMC_ORDER_FIX1',
                execution_revision=execution_revision(),
                training_execution_version=self.train_execution_receipt['execution_version'],
                native_routing_decisions=self.decisions, optimizer_updates=self.optimizer_updates,
                routing_decision_limit=None, update_limit=None, resolved_profile=self.compact,
                per_agent={sid: dict(routing_step=sat.DDQNA.step, replay_count=len(sat.DDQNA.experienceReplay.buffer),
                    target_counter=sat.DDQNA.i, updates=self.per_agent_updates.get(sid, 0),
                    optimizer_iterations=int(sat.DDQNA.qNetwork.optimizer.iterations.numpy())) for sid, sat in self.sats.items()},
                source_receipt=self.receipt, fixed_endpoint_selection=True,
                last_reliable_boundary=extra['last_reliable_boundary'],
                sufficiency='fixed full-episode adaptation budget; convergence not asserted')
            if self.compact.get('scale_revision'):
                identity['identity'] = 'LEO_ORIGINAL_FULL_ADAPTATION_BOUNDARY'
                identity['scale_revision'] = self.compact['scale_revision']
                identity['next_episode_seed'] = next_episode_seed
            if self.full_training_budget is not None:
                identity.update(training_routing_decisions=self.full_training_budget.admitted,
                                training_budget_limit=self.full_training_budget.limit,
                                training_budget_completed=self.full_training_budget.completed)
            (path / 'identity.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
            if boundary_task is not None:
                from .leo_checkpoint import seal_checkpoint
                if not attempt_relative:
                    raise ValueError('Durable compact checkpoint requires its exact attempt identity')
                terminal = json.loads((self.output / 'leo_result.json').read_text(encoding='utf-8'))
                if self.passive: self.passive.phase('checkpoint_readback')
                seal_checkpoint(path, boundary_task, attempt_relative, terminal)


            retained = {}
            for sid, sat in self.sats.items():
                retained[(str(path), sid, 'q')] = sat.DDQNA.qNetwork
                retained[(str(path), sid, 'target')] = sat.DDQNA.qTarget
            self.model_cache.clear()
            self.model_cache.update(retained)
            for member in path.iterdir():
                if member.is_file():
                    with member.open('rb+' if os.name == 'nt' else 'rb') as stream:
                        os.fsync(stream.fileno())
        if self.passive: self.passive.phase('checkpoint_saved')
        return str(path)

    def rebind_model_checkpoint(self, old, new):
        old, new = str(Path(old).resolve()), str(Path(new).resolve())
        for key in list(self.model_cache):
            if key[0] == old:
                self.model_cache[(new, key[1], key[2])] = self.model_cache.pop(key)
        return {'old': old, 'new': new, 'models_retained': len(self.model_cache)}

    def failure_audit(self):
        with (self.output / "partial_generated_observations.csv").open("x", newline="", encoding="utf-8") as stream:
            fields = ["id", "source", "destination", "generated_at", "full_at", "delivered_at"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for ID, item in self.generated.items():
                writer.writerow(dict(id=ID, source=item.source, destination=item.destination,
                                     generated_at=item.created, full_at=item.full_at, delivered_at=item.delivered))
        result = {"status": "PARTIAL_FAILURE_AUDIT", "actual_reached_time": float(self.env.now),
                  "planned_horizon": self.horizon, "completed_report_cycles": self.cycle,
                  "planned_report_cycles": self.H, "generated_observed": len(self.generated),
                  "delivered_observed": self.delivered_count, "routing_decisions": self.decisions,
                  "optimizer_updates": self.optimizer_updates, "native_G_observed": self.earth.rewards.total,
                  "native_lost_blocks": self.earth.lostBlocks, "engineering_errors": self.engineering_errors,
                  "S": None, "Lcap": None, "cohort_maturity_assumed": False,
                  "F": sum(b.forward_count for b in self.bridges.values()),
                  "B": sum(b.backward_count for b in self.bridges.values())}
        if self.flight_audit:
            result["physical_flight_audit"] = dict(self.flight_audit.counts, event_file="physical_flight_events.jsonl",
                execution_version=getattr(self, "release", {}).get("execution_version", "BRIDGE_PHYSICAL_FLIGHT_V2"), arrival_count_scope="satellite arrivals only; GT terminal arrivals excluded")
        if getattr(self, "release_config", None):
            result["release_config"] = self.release_config
            result["objective_settled"] = False
        for name, payload in (("partial_native_failure_receipt.json", result),
                              ("partial_report_writes.json", self.attacks),
                              ("partial_report_refreshes.json", self.refresh_receipts)):
            with (self.output / name).open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
        return result

    def finish(self):
        measure_end = self.horizon - 1
        cohort_count, on_time_count, lcap_sum = 0, 0, 0.
        ledger_path = self.output / ("generated_ledger.csv.gz" if self.compact else "generated_ledger.csv")
        open_ledger = gzip.open(ledger_path, "wt", newline="", encoding="utf-8") if self.compact else ledger_path.open("w", newline="", encoding="utf-8")
        with open_ledger as stream:
            fields = list(ledger_row("", GeneratedRecord(0, "", ""), measure_end))
            if self.compact:
                fields.append('size_bits')
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for ID, item in self.generated.items():
                row = ledger_row(ID, item, measure_end)
                if self.compact:
                    row['size_bits'] = self.m.BLOCK_SIZE
                writer.writerow(row)
                if row["cohort"]:
                    cohort_count += 1
                    on_time_count += row["on_time"]
                    lcap_sum += row["Lcap"]
        changes = sum(any(not self.np.array_equal(a, b) for a, b in zip(self.model_before[sid], sat.DDQNA.qNetwork.get_weights())) for sid, sat in self.sats.items())
        result = {"status": "TRAINING_CAPPED" if self.training_capped else ("COMPLETE" if self.cycle == self.H else "INCOMPLETE"), "cohort_count": cohort_count,
                  "generated_all": len(self.generated), "native_created_full_count": len(self.m.createdBlocks),
                  "delivered_all": self.delivered_count, "S": 100 * on_time_count / cohort_count if cohort_count else None,
                  "Lcap": lcap_sum / cohort_count if cohort_count else None,
                  "native_G": self.earth.rewards.total,
                  "native_reward_count": len(self.earth.rewards), "native_queue_summary": {"count": len(self.earth.queues), "sum": self.earth.queues.total},
                  "attack_attempts": len(self.attacks), "nonzero_deliveries": sum(a["nonzero"] for a in self.attacks),
                  "routing_decisions": self.decisions, "optimizer_updates": self.optimizer_updates,
                  "models_changed": changes, "native_lost_blocks": self.earth.lostBlocks,
                  "drop_instrumentation": {"enabled": True, "actual_native_action_events": len(self.drop_events),
                       "logged_lost_increment": sum(event["native_lost_increment"] for event in self.drop_events),
                       "event_file": "drop_events.jsonl", "snapshot_inference": False,
                       "other_native_lost_increment": self.earth.lostBlocks - sum(event["native_lost_increment"] for event in self.drop_events)},
                  "engineering_errors": self.engineering_errors,
                  "native_routing_exact_input_cache_hits": sum(model.routing_cache_hits for model, _ in self._evaluation_model_pool),
                  "native_routing_exact_input_cache_misses": sum(model.routing_cache_misses for model, _ in self._evaluation_model_pool),
                  "report_state_cache_hits": self.state_cache_hits,
                  "report_state_cache_native_parity_checks": self.state_cache_parity_checks,
                  "distance_reward_exact_input_cache_hits": self.distance_cache_hits,
                  "distance_reward_exact_input_cache_misses": self.distance_cache_misses,
                  "distance_reward_native_parity_checks": self.distance_cache_parity_checks,
                  "frozen_TF_requests_and_cache": {name: sum(bridge.cost_receipt()[name] for bridge in self.bridges.values())
                       for name in ("q_requests", "vjp_requests", "q_cache_hits", "vjp_cache_hits", "q_parity_checks",
                                    "vjp_parity_checks", "actual_native_F", "actual_native_B")},
                  "movement_events": self.movement_events,
                  "F": sum(b.forward_count for b in self.bridges.values()), "B": sum(b.backward_count for b in self.bridges.values()),
                  "time": float(self.env.now), "training": self.training, "identity": "TEST_ONLY"}
        if not self.training and changes:
            raise RuntimeError("Frozen evaluation mutated victim model weights")
        if self.compact:
            if self.training:
                result['execution_revision'] = execution_revision()
                result['training_execution_version'] = self.train_execution_receipt['execution_version']
            result['ledger_path'] = str(ledger_path)
            result['identity'] = 'COMPACT_FULL_EPISODE'
            if self.compact.get('scale_revision'):
                result['identity'] = 'ORIGINAL_FULL_EPISODE'
                result['scale_revision'] = self.compact['scale_revision']
            result['resolved_profile'] = self.compact
            result['block_size_bits'] = self.m.BLOCK_SIZE
            result['episode_routing_decisions'] = self.decisions - self.episode_base_decisions
            result['episode_optimizer_updates'] = self.optimizer_updates - self.episode_base_updates
            if self.full_training_budget is not None:
                result.update(training_routing_decisions=self.full_training_budget.admitted,
                    training_budget_limit=self.full_training_budget.limit,
                    training_budget_completed=self.full_training_budget.completed,
                    episode_training_routing_decisions=self.full_training_budget.admitted-self.episode_base_training_decisions,
                    physical_episode_finished_after_budget=self.full_training_budget.completed and self.cycle==self.H)
            result['native_loss'] = dict(count=self.training_loss_count, sum=self.training_loss_sum,
                mean=self.training_loss_sum / self.training_loss_count if self.training_loss_count else None)
            if self.training:
                loss_path = self.output / 'native_training_losses.csv.gz'
                with gzip.open(loss_path, 'wt', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['native_time_seconds', 'native_loss'])
                    for loss, native_time in self.earth.loss:
                        writer.writerow([native_time, loss])
                result['native_loss_curve'] = str(loss_path)
            result['per_agent_training'] = {sid: dict(step=sat.DDQNA.step, updates=self.per_agent_updates.get(sid, 0),
                replay_count=len(sat.DDQNA.experienceReplay.buffer), target_counter=sat.DDQNA.i) for sid,sat in self.sats.items()}
        if self.training:
            result["S"] = result["Lcap"] = None
            result["metrics_status"] = "TRAINING_NOT_AN_EVALUATION_SAMPLE"
        if self.engineering_errors:
            result["status"] = "FAILED_UPSTREAM_SOFTWARE_EVENT"
        if self.release_config:
            result["release_config"] = self.release_config
            result["execution_version"] = self.release["execution_version"]
            if result["status"] == "COMPLETE" and self.service_objective:
                settlement = self.service_objective.settle(float(self.env.now))
                if settlement["cohort_count"] != cohort_count or not math.isclose(settlement["Lcap"], result["Lcap"], rel_tol=0., abs_tol=1e-10):
                    raise RuntimeError("REALIZED_ATTACKER_OBJECTIVE_DISAGREES_WITH_FULL_GENERATED_LEDGER")
                result["service_objective"] = settlement
                (self.output / "service_objective_settlement.json").write_text(json.dumps(settlement, indent=2), encoding="utf-8")
        if self.closeout_evidence:
            result["closeout_evidence"] = dict(enabled=True, version="LEO_CLOSEOUT_OBSERVER_V1", counts=self.closeout_counts,
                files=["closeout_report_writes.jsonl", "closeout_native_consumption.jsonl", "closeout_model_calls.jsonl"],
                scope="Append-only observations of existing writes, physical routing and model calls; no extra model query or RNG draw")
        if self.flight_audit:
            result["physical_flight_audit"] = dict(self.flight_audit.counts, event_file="physical_flight_events.jsonl",
                execution_version=self.release["execution_version"], arrival_count_scope="satellite arrivals only; GT terminal arrivals excluded")
        (self.output / "leo_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (self.output / "report_writes.json").write_text(json.dumps(self.attacks, indent=2), encoding="utf-8")
        (self.output / "report_refreshes.json").write_text(json.dumps(self.refresh_receipts, indent=2), encoding="utf-8")
        return result
