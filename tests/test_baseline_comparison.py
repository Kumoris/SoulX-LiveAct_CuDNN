import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.baseline_comparison_config import REGISTRY, configuration, matrix, schedule, audit_effective, validate_control
from scripts.baseline_comparison_analysis import SCALARS, analyze_rows, pair_rows, paired_effect, strict_summary
from scripts.hopper_baseline_comparison import configured_turn, configure_replay
from scripts.hopper_resident_transport import Turn
from model_liveact.first_step_replay import FirstStepReplay


def row(variant, pair=0, **extra):
    base=dict(phase='measure',comparison_id='M1',fixture='c2',pair_id=pair,variant=variant,
        name=f'{variant}-{pair}',status='completed',effective_config_verified=True,allocation='same',source_version='same',
        first_readable_seconds=3 if variant=='B0' else 2.8,
        strict_cpu_intervals=[1.62,1.64],strict_encoded_intervals=[1.63,1.65])
    for key in SCALARS:base.setdefault(key,1.)
    base.update(extra)
    return base


class RegistryTests(unittest.TestCase):
    def test_matrix_is_seven_configs_and_each_ablation_changes_one_factor(self):
        self.assertEqual(len(REGISTRY),7)
        for i in range(1,6):
            a=configuration('B5').record();b=configuration(f'B5-minus-O{i}').record()
            self.assertEqual(sum(a[k]!=b[k] for k in a if k!='name'),1)
        with self.assertRaises(ValueError):configuration('off')
        with self.assertRaises(ValueError):configuration('N1')
        self.assertEqual(configuration('N1',allow_n1=True).drain_after_dit,1)

    def test_balanced_fixed_schedule_and_independent_b5_pairs(self):
        self.assertEqual(len(schedule('M1')),32)
        self.assertEqual(sum(len(schedule(f'M2-O{i}')) for i in range(1,6)),80)
        first=[r['variant'] for r in schedule('M1') if r['fixture']=='c2'][:8]
        self.assertEqual(first,['B0','B5','B5','B0','B5','B0','B0','B5'])
        with self.assertRaises(ValueError):schedule('M1',pairs=4)

    def test_control_cannot_route_by_prefix_or_contain_formal_profiling(self):
        c=dict(turn_id='baseline-looking',variant='B5',phase='measure',state_audit=False,probe=False)
        self.assertTrue(validate_control(c,'baseline-looking').replay)
        with self.assertRaises(ValueError):validate_control(c,'candidate-looking')
        with self.assertRaises(ValueError):validate_control(dict(c,probe=True),'baseline-looking')

    def test_real_turn_reads_explicit_packet_granularity_and_preserves_samples(self):
        original=Turn.__init__
        for name in REGISTRY:
            cfg=configuration(name)
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                control=dict(turn_id='candidate-prefix',variant=name,phase='preflight',state_audit=False,probe=False)
                (root/'comparison-control.json').write_text(json.dumps(control))
                t=Turn.__new__(Turn)
                configured_turn(original)(t,root,control['turn_id'],{},.02)
                try:
                    payload=bytes(range(256))*25
                    t.push(0,payload[:3200]);t.push(1,payload[3200:])
                    packet,eof=t.queue.read_packet()
                    self.assertEqual(packet,payload[:cfg.packet_samples*2])
                    if cfg.packet_samples==1600:
                        self.assertEqual(t.queue.read_packet()[0],payload[3200:])
                    self.assertEqual(t.data['_baseline_comparison']['variant'],name)
                    self.assertEqual(t.queue.p0_packet_samples,cfg.packet_samples)
                finally:t.cancel()

    def test_disabled_replay_releases_cached_tensors_and_switch_invalidates(self):
        replay=FirstStepReplay(None,lambda v:v)
        replay.entry={'kv':{}}
        configure_replay(replay,{},configuration('B0'),False)
        self.assertIsNone(replay.entry);self.assertFalse(replay.stats['enabled'])
        sentinel={'kv':{}}
        replay.entry=sentinel
        configure_replay(replay,{},configuration('B5'),False)
        self.assertIs(replay.entry,sentinel)
        configure_replay(replay,{},configuration('B5'),True)
        self.assertIsNone(replay.entry)


class StatisticsTests(unittest.TestCase):
    def test_strict_intervals_check_both_ranks_endpoints_and_release_eos(self):
        from scripts.baseline_comparison_worker import output_intervals
        chunks=[dict(frames=21 if i==0 else 32,readable_at=i*1.6+.4) for i in range(5)]
        outputs=[[dict(completed_at=i*1.6+.1) for i in range(5)] for _ in (0,1)]
        completions=[[dict(source_eof=False) for _ in chunks] for _ in (0,1)]
        features=[[dict(source_eof_received=False) for _ in chunks] for _ in (0,1)]
        rows=output_intervals(chunks,outputs,completions,features,20)
        self.assertEqual([r['block'] for r in rows if not r['reasons']],[2,3])
        completions[1][1]['source_eof']=True
        outputs[1][3]['completed_at']=21
        rows=output_intervals(chunks,outputs,completions,features,20)
        self.assertFalse([r for r in rows if not r['reasons']])
        self.assertIn('source_eos_at_endpoint_or_release',rows[1]['reasons'])
        self.assertIn('output_after_wall_eos',rows[2]['reasons'])

    def test_pairing_uses_identity_not_input_order(self):
        rows=[row('B5',1),row('B0',0),row('B0',1),row('B5',0)]
        pairs,issues=pair_rows(rows,'M1','c2',2)
        self.assertFalse(issues)
        self.assertEqual([(a['pair_id'],b['pair_id']) for a,b in pairs],[(0,0),(1,1)])
        self.assertAlmostEqual(paired_effect(pairs,'first_readable_seconds')['paired_mean'],.2)

    def test_duplicates_are_not_silently_zipped(self):
        with self.assertRaises(ValueError):pair_rows([row('B0'),row('B0'),row('B5')],'M1','c2',1)

    def test_missing_failed_and_cross_allocation_pairs_remain_insufficient(self):
        for rows in ([row('B0')],[row('B0'),row('B5',status='failed')],
                     [row('B0'),row('B5',allocation='other')]):
            pairs,issues=pair_rows(rows,'M1','c2',1)
            self.assertTrue(issues);self.assertFalse(pairs)

    def test_empty_strict_does_not_hide_other_material_or_latency(self):
        rows=[row('B0',strict_cpu_intervals=[]),row('B5'),
              row('B0',fixture='human'),row('B5',fixture='human')]
        groups=analyze_rows(rows,{'M1':1})
        self.assertEqual(groups['M1/c2']['baseline_strict']['evidence_status'],'insufficient')
        self.assertEqual(groups['M1/human']['baseline_strict']['evidence_status'],'complete')
        self.assertEqual(groups['M1/c2']['metrics']['first_readable_seconds']['evidence_status'],'complete')
        self.assertFalse(groups['M1/c2']['baseline_strict']['realtime_passed'])

    def test_nan_is_not_zero_and_resource_cost_is_not_candidate_rejection(self):
        self.assertIsNone(strict_summary([row('B0',strict_cpu_intervals=[float('nan')])])['cpu_fps'])
        rows=[row('B0',gpu_peak_allocated_bytes=[40*2**30]*2),row('B5',gpu_peak_allocated_bytes=[47*2**30]*2)]
        group=analyze_rows(rows,{'M1':1})['M1/c2']
        self.assertEqual(group['memory_GiB']['gpu_peak_allocated_bytes'][0]['paired_mean_increment'],7)
        self.assertNotIn('adoption',group)

    def test_missing_primary_metric_cannot_mark_core_evidence_complete(self):
        result=analyze_rows([row('B0'),row('B5',extra_start_buffer_seconds=None)],{'M1':1})
        self.assertEqual(result['M1/c2']['evidence_status'],'insufficient')

