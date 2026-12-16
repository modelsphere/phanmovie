"""Joint MSR classification/rewrite and atomic reference layout regressions."""
import json
from unittest import TestCase, mock

from phanmovie_service.api.v3 import parse_request
from app.config import Settings
from phanmovie_service.preprocess import EnhancerConfig, PreprocessError
from phanmovie_service.preprocess_msr import MsrReferences, _parse_auto_background, enhance_msr


class BackgroundProtocolTests(TestCase):
    def body(self, **extra):
        return dict(model='phan-m1', content=[{'type': 'text', 'text': 'Image1 moves'},
                    {'type': 'image_url', 'image_url': 'https://host/1.png'}], **extra)

    def test_three_auto_states_and_explicit_skip(self):
        for extra in ({}, {'background_image': None}, {'background_image': ''}, {'background_image': '  '}):
            _, params, _, _ = parse_request(self.body(**extra), Settings())
            self.assertTrue(params['auto_classify_background'])
            self.assertIsNone(params['background_image'])
        _, params, _, _ = parse_request(self.body(background_image='skipped'), Settings())
        self.assertFalse(params['auto_classify_background'])
        self.assertIsNone(params['background_image'])

    def test_explicit_background_content_or_top_level_is_respected(self):
        body = self.body()
        body['content'].append({'type': 'image_url', 'role': 'background_image', 'image_url': 'https://host/bg.png'})
        _, params, _, _ = parse_request(body, Settings())
        self.assertFalse(params['auto_classify_background'])
        self.assertEqual(params['background_image'], 'https://host/bg.png')
        with self.assertRaises(ValueError):
            parse_request({**body, 'background_image': 'skipped'}, Settings())
        with self.assertRaises(ValueError):
            parse_request({**body, 'background_image': 'https://host/other.png'}, Settings())
        _, params, _, _ = parse_request(self.body(background_image='https://host/bg.png'), Settings())
        self.assertFalse(params['auto_classify_background'])
        self.assertEqual(params['background_image'], 'https://host/bg.png')
        with self.assertRaises(ValueError):
            parse_request(self.body(background_image=[]), Settings())

    def test_top_level_background_cannot_bypass_first_frame_exclusion(self):
        body = self.body(background_image='https://host/bg.png')
        body['content'][1]['role'] = 'first_frame'
        with self.assertRaises(ValueError):
            parse_request(body, Settings())

    def test_fifth_candidate_survives_until_detection(self):
        body = self.body()
        body['content'] += [{'type': 'image_url', 'image_url': f'https://host/{i}.png'} for i in range(2, 6)]
        _, params, _, warnings = parse_request(body, Settings())
        self.assertEqual(len(params['reference_images']), 5)
        self.assertFalse(warnings)
        _, params, _, warnings = parse_request({**body, 'background_image': 'skipped'}, Settings())
        self.assertEqual(len(params['reference_images']), 4)
        self.assertEqual(len(warnings), 1)


class JointEnhancerTests(TestCase):
    def refs(self, n=3, audio=()):
        return MsrReferences(tuple(f'/{i}.png' for i in range(1, n+1)), None, frozenset(audio), True)

    def response(self, n=3, bg=1):
        return json.dumps({**{f'Image{i}': f'description {i}' for i in range(1, n+1)},
                           'enhanced_prompt': 'Image2 follows Image3 through Image1.',
                           'background_image_index': bg})

    def test_background_first_is_moved_last_and_numbers_are_remapped_once(self):
        prompt, parsed, refs, layout = _parse_auto_background(self.response(), self.refs(), 'msr_two_stages')
        self.assertEqual(refs.subject_uris, ('/2.png', '/3.png'))
        self.assertEqual(refs.background_uri, '/1.png')
        self.assertIn('Image3: Scene. description 1', prompt)
        self.assertIn('Image1 follows Image2 through Image3.', prompt)
        self.assertEqual(layout['input_to_slot'], {'2': 1, '3': 2, '1': 3})

    def test_no_background_and_five_image_layout(self):
        _, _, refs, layout = _parse_auto_background(self.response(bg=None), self.refs(), 'dfr_msr')
        self.assertIsNone(refs.background_uri)
        self.assertEqual(layout['subject_input_indices'], [1, 2, 3])
        _, _, refs, _ = _parse_auto_background(self.response(n=5, bg=5), self.refs(5), 'msr_two_stages')
        self.assertEqual(len(refs.subject_uris), 4)
        self.assertEqual(refs.background_uri, '/5.png')
        with self.assertRaises(PreprocessError):
            _parse_auto_background(self.response(n=5, bg=None), self.refs(5), 'msr_two_stages')

    def test_audio_ownership_is_preserved_and_invalid_classification_rejected(self):
        prompt, _, refs, layout = _parse_auto_background(self.response(bg=3), self.refs(audio=(1, 2)), 'msr_two_stages')
        self.assertEqual(refs.audio_slots, frozenset({1, 2}))
        self.assertIn('Audio2: the reference audio belongs to Image2.', prompt)
        self.assertEqual(layout['audio_input_to_slot'], {'1': 1, '2': 2})
        for bg in (0, 4, True, '1', 1.0, 1):
            with self.assertRaises(PreprocessError):
                _parse_auto_background(self.response(bg=bg), self.refs(audio=(1,)), 'msr_two_stages')
        obj = json.loads(self.response()); del obj['background_image_index']
        with self.assertRaises(PreprocessError):
            _parse_auto_background(json.dumps(obj), self.refs(), 'msr_two_stages')

    def test_one_call_per_model_combines_classification_and_rewrite_and_retries_validation(self):
        cfg = EnhancerConfig(base_url='https://enhancer', model='first,second')
        with mock.patch('phanmovie_service.preprocess_msr.image_to_data_url', side_effect=lambda u: 'data:'+u), \
             mock.patch('phanmovie_service.preprocess.load_guidance', return_value='rules'), \
             mock.patch('phanmovie_service.preprocess.chat_once', side_effect=[self.response(bg='invalid'), self.response()]) as chat:
            prompt, info = enhance_msr('original', self.refs(), cfg=cfg, workflow_name='msr_two_stages')
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(info['model'], 'second')
        self.assertEqual(info['reference_layout']['background_input_index'], 1)
        for call in chat.call_args_list:
            content = call.args[1]['messages'][-1]['content']
            self.assertIn('background_image_index', content[0]['text'])
            self.assertEqual(sum(part['type'] == 'image_url' for part in content), 3)
        self.assertIn('Image1 follows Image2 through Image3.', prompt)
