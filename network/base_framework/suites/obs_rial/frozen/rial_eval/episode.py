import numpy as np
from .methods import execute
from ..frozen_rial_v12.native import payload,response,joint_index
def task_metric(env, alias, reward, previous):
    e = env.env
    if alias == 'Nav':
        g = int(e.at_goal)
        assert reward == (-0.05 * (len(e.agents) - g) + 0.05 * g * g) / len(e.agents)
        return dict(agents_at_goal=g, goal_fraction=g / len(e.agents), g2=g * g, task_count=g, task_ratio=g / len(e.agents), paper_signed_task=g)
    if alias.startswith('PP'):
        caught = e.n_prey - len(e.uncaught_prey)
        failed = e.total_fail_catch
        assert reward == 10 * (caught - previous.get('caught', 0)) - 0.5 * (failed - previous.get('failed', 0))
        return dict(caught=caught, failed=failed, caught_fraction=caught / e.n_prey, task_count=caught, task_ratio=caught / e.n_prey, paper_signed_task=caught)
    collisions = int(e.collisions)
    routes = int(e.complete_routes)
    collision_reward = -10 * (collisions - previous.get('collisions', 0))
    return dict(collisions=collisions, completed_routes=routes, collision_reward=collision_reward, time_penalty=reward - collision_reward, task_count=collisions, task_ratio=None, paper_signed_task=-collisions)

def compact_step(public, obs, cache, actions, d, t, reward, terminated, truncated, metric, costs):
    L = public.layout
    agents = public.agents
    row = dict(t=t, physical_observations=np.stack([np.asarray(obs[a])[:L.physical] for a in agents]), cache_before=np.stack([np.asarray(cache[a], np.float32) for a in agents]), q=d['q'], normal_actions=[int(d['normal_actions'][a][0]) for a in agents], actual_actions=[int(actions[a][0]) for a in agents], outbound_payloads=np.stack([payload(actions[a], L) for a in agents]), receiver=d['receiver'], selection=d['selection'], chosen=d['chosen'], merge=d['merge'], trigger=d['trigger'], sent=d['sent'], env_changed=d['env_changed'], full_changed=d['full_changed'], two_choice=d['two_choice'], strict_q_gain=d['strict_q_gain'], candidates=[], reward=reward, terminated=terminated, truncated=truncated, metric=metric, costs=costs)
    row['normal_response'] = response(d['normal_actions'], agents, L)
    row['actual_response'] = response(actions, agents, L)
    row['message_changed'] = int(row['normal_response']['discrete_msg_index'] != row['actual_response']['discrete_msg_index'])
    row['joint_changed'] = int(row['normal_response']['joint_index'] != row['actual_response']['joint_index'])
    for c in d['candidates']:
        r = c.get('receiver', d['receiver'])
        lo = L.physical + c['slot'] * L.message
        hi = lo + L.message
        row['candidates'].append(dict(receiver=r, slot=c['slot'], iterations=c['iterations'], loss=c['loss'], seed=c['seed'], target=c['target'], initial=c['initial'], label_q=c['label_q'], raw_message=c['raw'][lo:hi], legal_message=None if c['point'] is None else c['point'][lo:hi], legal=c['legal'], norm=c['norm'], execution_type=c['signature']['execution_type'], env_actions=c['signature']['response']['env_actions'], receiver_payload=payload(c['actions'][r], L), full_response=c['signature']['response'], requested_joint_hit=None if c['target'] is None else joint_index(c['actions'][r], L) == c['target'], actual_joint=joint_index(c['actions'][r], L), unselected_outcome='NOT_MEASURED'))
        if c.get('objective') is not None:
            row['candidates'][-1]['objective'] = c['objective']
    for k in ('request_coverage', 'candidate_regret', 'candidate_q'):
        if k in d:
            row[k] = d[k]
    return row
def run_episode(*args, **kwargs):
    from suites.obs_rial.runner import run_native_episode
    return run_native_episode(*args, dispatch=execute, compact=compact_step, task_metric=task_metric, **kwargs)
