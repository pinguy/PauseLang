import unittest
from PauseLang_v0_7_13 import PauseLangVM, TimeQuantizer, PauseLangCompiler, SPEC

class BoundaryHardening(unittest.TestCase):
    def test_malformed_timing(self):
        for pause in (None, '0.045', True, [], {}, complex(1,2), 10**400, 1e308, float('nan'), float('inf')):
            for sync in (True, False):
                for strict_sync in (True, False):
                    with self.subTest(type=type(pause), sync=sync, strict_sync=strict_sync):
                        result = PauseLangVM(trap_policy='halt').execute([42,0], [pause,.150], sync=sync, strict_sync=strict_sync)
                        self.assertEqual(result['traps'], ['INVALID_INSTRUCTION'])
                        self.assertEqual(result['final_state']['stack'], [])
                        self.assertTrue(result['halted'])
    def test_bad_calibration_atomic(self):
        for mode in ('offset','affine'):
            q=TimeQuantizer(calibration=mode)
            self.assertTrue(q.calibrate(SPEC['sync_phrase']))
            before=(q.scale_estimate,q.drift_estimate,list(q.calibration_history))
            for bad in (None, '0.29', True, 10**400, 1e308, float('nan')):
                self.assertFalse(q.calibrate([bad,.30]))
                self.assertFalse(q.calibrate([bad,bad]))
                self.assertEqual((q.scale_estimate,q.drift_estimate,list(q.calibration_history)),before)
    def run_program(self, source, mode):
        pauses,data,_,labels=PauseLangCompiler.compile(source)
        return PauseLangVM(memory_mode=mode,trap_policy='halt').execute(data,pauses,labels=labels)
    def test_strict_setix_preserves_state(self):
        for index in (-1,256,10**100):
            result=self.run_program(f'CONST 7\nSETIX\nCONST {index}\nSETIX\nHALT','strict')
            self.assertEqual(result['traps'],['INVALID_MEMORY'])
            self.assertEqual(result['final_state']['ix'],7)
            self.assertEqual(result['final_state']['stack'],[index])
    def test_strict_incix_boundary(self):
        result=self.run_program('CONST 255\nSETIX\nINCIX\nHALT','strict')
        self.assertEqual(result['traps'],['INVALID_MEMORY'])
        self.assertEqual(result['final_state']['ix'],255)
    def test_wrap_mode_unchanged(self):
        result=self.run_program('CONST -1\nSETIX\nINCIX\nGETIX\nHALT','wrap')
        self.assertEqual(result['traps'],['HALT'])
        self.assertEqual(result['final_state']['stack'],[0])
    def test_valid_strict_indexed_memory(self):
        result=self.run_program('CONST 254\nSETIX\nINCIX\nCONST 42\nSTOREI\nLOADI\nHALT','strict')
        self.assertEqual(result['traps'],['HALT'])
        self.assertEqual(result['final_state']['stack'],[42])
        self.assertEqual(result['final_state']['memory'],{255:42})
