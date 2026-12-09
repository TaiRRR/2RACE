from __future__ import annotations

import inspect
import json
import math
import textwrap


def node_key(node):
    return str(node.ID if hasattr(node, "orbPlane") else node.name)


class FlightAudit:
    def __init__(self, output):
        self.output = output
        self.counts = dict(started=0, dispatched=0, interrupted=0, satellite_arrivals=0,
                           repaired_arrivals=0, native_GSL_endpoint_changes=0,
                           registered_buffer_rebindings=0, invariant_failures=0)
        self.events = output / "physical_flight_events.jsonl"
        self.events.touch(exist_ok=False)

    def event(self, kind, **data):
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(kind=kind, **data)) + "\n")

    def fail(self, reason, **data):
        self.counts["invariant_failures"] += 1
        self.event("PHYSICAL_FLIGHT_INVARIANT_FAILURE", reason=reason, **data)
        raise RuntimeError("Native physical flight invariant: " + reason)

    def begin(self, sender, block, receiver):
        if hasattr(block, "_tmc_physical_flight"):
            self.fail("block already owns an unconsumed physical flight", block_id=str(block.ID))
        path = [list(step) for step in block.QPath]
        ids = [str(step[0]) for step in path]
        source, target = node_key(sender), node_key(receiver)
        is_satellite = hasattr(receiver, "orbPlane")
        expected = ids[-3:-1] if is_satellite else ids[-2:]
        if expected != [source, target]:
            self.fail("service-start path does not identify actual sender/receiver",
                      block_id=str(block.ID), sender=source, receiver=target, path=path,
                      time=float(sender.env.now))
        block._tmc_physical_flight = dict(block_id=str(block.ID), sender=source,
            receiver=target, service_start_receiver=target, started_at=float(sender.env.now), path_at_service_start=path,
            dispatched_at=None, sender_object=sender, receiver_object=receiver)
        self.counts["started"] += 1

    def registered_buffer(self, sender, block, receiver, is_satellite, is_intra, previous):
        if is_satellite:
            buffers = sender.sendBufferSatsIntra if is_intra else sender.sendBufferSatsInter
            matches = [buffer for buffer in buffers if str(buffer[2]) == node_key(receiver)]
            if len(matches) != 1:
                self.fail("actual endpoint has no unique registered send buffer", block_id=str(block.ID))
            current = matches[0]
        else:
            current = sender.sendBufferGT
        if not current[1] or current[1][0] is not block:
            self.fail("registered buffer head changed during service", block_id=str(block.ID),
                      sender=node_key(sender), receiver=node_key(receiver),
                      actual_head_id=str(current[1][0].ID) if current[1] else None)
        if current is not previous:
            self.counts["registered_buffer_rebindings"] += 1
            self.event("ACTUAL_REGISTERED_BUFFER_REBIND", block_id=str(block.ID),
                       sender=node_key(sender), receiver=node_key(receiver), time=float(sender.env.now),
                       same_block_object=True)
        return current

    def dispatched(self, sender, block, receiver, actual_head, service_time, propagation_time):
        flight = getattr(block, "_tmc_physical_flight", None)
        if not flight or actual_head is not block or flight["sender_object"] is not sender:
            self.fail("service-end block identity changed", block_id=str(block.ID),
                      actual_head_id=str(getattr(actual_head, "ID", None)),
                      sender=node_key(sender), receiver=node_key(receiver), time=float(sender.env.now))
        if (float(service_time) != flight["planned_service_time"] or float(propagation_time) != flight["planned_propagation_time"]
                or not math.isclose(float(sender.env.now), flight["started_at"] + service_time, rel_tol=0, abs_tol=1e-9)):
            self.fail("native service duration changed", block_id=str(block.ID))
        if flight["receiver_object"] is not receiver:
            if hasattr(sender, "orbPlane") and hasattr(receiver, "orbPlane"):
                self.fail("fixed ISL endpoint changed", block_id=str(block.ID))


            self.counts["native_GSL_endpoint_changes"] += 1
            self.event("NATIVE_GSL_HANDOFF_ENDPOINT_CHANGE", block_id=str(block.ID),
                       sender=flight["sender"], service_start_receiver=flight["receiver"],
                       actual_handoff_receiver=node_key(receiver), time=float(sender.env.now),
                       native_service_time=service_time, native_propagation_time=propagation_time)
            flight.update(receiver=node_key(receiver), receiver_object=receiver)
        flight.update(dispatched_at=float(sender.env.now), service_time=float(service_time),
                      propagation_time=float(propagation_time))
        self.counts["dispatched"] += 1

    def timed(self, block, service_time, propagation_time):
        block._tmc_physical_flight.update(planned_service_time=float(service_time),
                                         planned_propagation_time=float(propagation_time))

    def interrupted(self, sender, block):
        if block is not None:
            flight = getattr(block, "_tmc_physical_flight", None)
            if flight and flight["sender_object"] is sender and flight["dispatched_at"] is None:
                del block._tmc_physical_flight
                self.counts["interrupted"] += 1

    def arrive(self, receiver, block):
        flight = getattr(block, "_tmc_physical_flight", None)
        if (not flight or flight["receiver_object"] is not receiver or flight["dispatched_at"] is None
                or flight["block_id"] != str(block.ID)):
            self.fail("arrival has no matching completed physical send", block_id=str(block.ID),
                      receiver=node_key(receiver), time=float(receiver.env.now))
        if not math.isclose(float(receiver.env.now), flight["dispatched_at"] + flight["propagation_time"], rel_tol=0, abs_tol=1e-9):
            self.fail("arrival time differs from native propagation event", block_id=str(block.ID))
        saved = [list(step) for step in flight["path_at_service_start"]]
        if not hasattr(flight["sender_object"], "orbPlane") and saved[-2][0] != node_key(receiver):

            saved[-2] = [node_key(receiver), math.degrees(receiver.longitude), math.degrees(receiver.latitude)]
        current = block.QPath
        saved_ids, current_ids = [str(x[0]) for x in saved], [str(x[0]) for x in current]
        repaired = False
        if current_ids != saved_ids:
            if (len(current_ids) != len(saved_ids) or current_ids[:-2] != saved_ids[:-2]
                    or current_ids[-1] != saved_ids[-1]):
                self.fail("path mutation exceeds planned next-hop field", block_id=str(block.ID),
                          sender=flight["sender"], receiver=node_key(receiver),
                          path_at_service_start=saved, path_at_arrival=current,
                          time=float(receiver.env.now))
            before = [list(step) for step in current]
            block.QPath = [list(step) for step in saved]
            repaired = True
            self.counts["repaired_arrivals"] += 1
            evidence = {key: value for key, value in flight.items() if not key.endswith("_object")}
            evidence.update(arrived_at=float(receiver.env.now), path_before_repair=before,
                            path_after_repair=[list(step) for step in block.QPath],
                            physical_receiver=node_key(receiver), actual_block_object_preserved=True)
            block._tmc_arrival_repair = evidence
            self.event("ACTUAL_PHYSICAL_ARRIVAL_PATH_REPAIR", **evidence)
        self.counts["satellite_arrivals"] += 1
        del block._tmc_physical_flight
        return repaired

    def chosen_action(self, block, satellite, next_hop):
        evidence = getattr(block, "_tmc_arrival_repair", None)
        if evidence is not None:
            actual_neighbors = [str(row[1].ID) for row in satellite.intraSats + satellite.interSats]
            next_id = str(next_hop[0]) if isinstance(next_hop, list) else None
            self.event("REPAIRED_ARRIVAL_NATIVE_ACTION", block_id=str(block.ID),
                       receiver=node_key(satellite), time=float(satellite.env.now),
                       native_next_hop=next_hop, actual_neighbor_ids=actual_neighbors,
                       next_hop_is_actual_neighbor=next_id in actual_neighbors if next_id else None)
            del block._tmc_arrival_repair


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Frozen native source repair anchor changed: " + old[:80])
    return source.replace(old, new, 1)


def patch_sources(satellite_send, gateway_send, satellite_receive):
    sat = textwrap.dedent(satellite_send)
    sat = replace_once(sat, "    while True:\n", "    active_block = None\n    while True:\n")
    sat = replace_once(sat, "            yield sendBuffer[0][0]\n", "            yield sendBuffer[0][0]\n            active_block = sendBuffer[1][0]\n            _tmc_flight.begin(self, active_block, destination[1] if isSat else self.linkedGT)\n")
    sat = replace_once(sat, "            # ANCHOR KPI: txLatency ISL", "            sendBuffer = _tmc_flight.registered_buffer(self, active_block, receiver, isSat, isIntra, sendBuffer)\n            _tmc_flight.dispatched(self, active_block, receiver, sendBuffer[1][0], timeToSend, propTime)\n            # ANCHOR KPI: txLatency ISL")
    wait = "                yield self.env.timeout(timeToSend)"
    if sat.count(wait) != 2:
        raise RuntimeError("Native satellite service wait anchor changed")
    sat = sat.replace(wait, "                _tmc_flight.timed(active_block, timeToSend, propTime)\n" + wait)
    sat = replace_once(sat, "            sendBuffer[1][0].txLatency += timeToSend", "            active_block.txLatency += timeToSend")
    sat = replace_once(sat, "            receiver.createReceiveBlockProcess(sendBuffer[1][0], propTime)", "            receiver.createReceiveBlockProcess(active_block, propTime)")
    sat = replace_once(sat, "        except simpy.Interrupt:", "            active_block = None\n        except simpy.Interrupt:\n            _tmc_flight.interrupted(self, active_block)")
    gt = textwrap.dedent(gateway_send)
    gt = replace_once(gt, "        # calculate propagation time and transmission time", "        active_block = self.sendBuffer[1][0]\n        _tmc_flight.begin(self, active_block, self.linkedSat[1])\n        # calculate propagation time and transmission time")
    gt = replace_once(gt, "        # ANCHOR KPI: txLatency send block from GT", "        _tmc_flight.dispatched(self, active_block, self.linkedSat[1], self.sendBuffer[1][0], timeToSend, propTime)\n        # ANCHOR KPI: txLatency send block from GT")
    gt = replace_once(gt, "        yield self.env.timeout(timeToSend)", "        _tmc_flight.timed(active_block, timeToSend, propTime)\n        yield self.env.timeout(timeToSend)")
    gt = replace_once(gt, "        self.sendBuffer[1][0].txLatency += timeToSend", "        active_block.txLatency += timeToSend")
    gt = replace_once(gt, "        self.linkedSat[1].createReceiveBlockProcess(self.sendBuffer[1][0], propTime)", "        self.linkedSat[1].createReceiveBlockProcess(active_block, propTime)")
    rx = textwrap.dedent(satellite_receive)
    rx = replace_once(rx, "    block.checkPoints.append(self.env.now)", "    block.checkPoints.append(self.env.now)\n    _tmc_flight.arrive(self, block)")
    return sat, gt, rx


def install(module, output):
    audit = FlightAudit(output)
    module.__dict__["_tmc_flight"] = audit
    originals = (module.Satellite.sendBlock, module.Gateway.sendBlock, module.Satellite.receiveBlock)
    sources = patch_sources(*(inspect.getsource(function) for function in originals))
    for owner, name, source in zip((module.Satellite, module.Gateway, module.Satellite),
                                   ("sendBlock", "sendBlock", "receiveBlock"), sources):
        namespace = dict(module.__dict__)
        exec(compile(source, str(output / (owner.__name__ + "_" + name + ".native_patch.py")), "exec"), namespace)
        setattr(owner, name, namespace[name])
        (output / (owner.__name__ + "_" + name + ".native_patch.py")).write_text(source, encoding="utf-8")
    return audit
