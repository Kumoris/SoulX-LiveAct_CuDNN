"""Keep native attention opt-in and preserve all original audio projection math."""
import ast
from pathlib import Path
import unittest

from model_liveact.native_cudnn_attention import audio_forward_tree


class NativeAudioTransformTests(unittest.TestCase):
    def test_actual_projection_norm_and_audio_slice_math_is_unchanged(self):
        source=Path('model_liveact/model_memory_sp.py').read_text()
        module=ast.parse(source)
        cls=next(node for node in module.body if isinstance(node,ast.ClassDef) and node.name=='SingleStreamAttention')
        function=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='forward')
        tree=audio_forward_tree(ast.unparse(function))
        tree.body[0].name='forward'
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='_hopper_cudnn_sdpa':
                node.func=ast.parse('torch.nn.functional.scaled_dot_product_attention',mode='eval').body
        self.assertEqual(ast.dump(function,include_attributes=False),ast.dump(tree.body[0],include_attributes=False))

    def test_missing_or_additional_attention_path_is_rejected(self):
        for source in ('def forward():\n    return 1',
                       'def forward(q,k,v):\n    torch.nn.functional.scaled_dot_product_attention(q,k,v)\n    return torch.nn.functional.scaled_dot_product_attention(q,k,v)'):
            with self.assertRaises(ValueError):audio_forward_tree(source)


if __name__=='__main__':unittest.main()
