#!/usr/bin/env python3
"""Offline regression checks for the Qwen agent; no model or GPU required."""
import ast
import importlib.util
import pathlib
import types
import tempfile
import unittest
from unittest import mock

HERE=pathlib.Path(__file__).parent
SOURCE=HERE/'qwen.py'
ast.parse(SOURCE.read_text(),filename=str(SOURCE))
spec=importlib.util.spec_from_file_location('qwen_agent_under_test',SOURCE)
agent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

class AgentRegression(unittest.TestCase):
    def test_multiple_unlabeled_shell_blocks(self):
        message='''First:
```
echo checking
```
```bash
systemctl show -p ActiveState example.service
```'''
        blocks=agent.extract_scripts(message)
        self.assertEqual(len(blocks),2)
        self.assertEqual(blocks[1],'systemctl show -p ActiveState example.service')

    def test_ignore_echo_only(self):
        self.assertTrue(agent.echo_only('set -euo pipefail\necho "Hello"\nprintf "Ready"'))
        self.assertFalse(agent.echo_only('echo "Check"\nsystemctl show example.service'))

    def test_preflight_known_disabled_searcher(self):
        p=types.SimpleNamespace(returncode=0,stdout='ActiveState=inactive\nUnitFileState=disabled\n')
        with mock.patch.object(agent.subprocess,'run',return_value=p), \
             mock.patch.object(agent.shutil,'which',return_value=None), \
             mock.patch.object(agent.pathlib.Path,'is_dir',return_value=False), \
             mock.patch.object(agent.pathlib.Path,'read_text',return_value=''):
            self.assertTrue(agent.preflight_searcher('Убери Searcher из автозагрузки'))

    def test_preflight_does_not_skip_enabled_service(self):
        p=types.SimpleNamespace(returncode=0,stdout='ActiveState=active\nUnitFileState=enabled\n')
        with mock.patch.object(agent.subprocess,'run',return_value=p):
            self.assertFalse(agent.preflight_searcher('Убери Searcher из автозагрузки'))

    def test_instruction_written_compactly_and_reused(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agent,'INSTRUCTIONS',pathlib.Path(tmp)):
            agent.save_instruction('disable_linux_service_autostart.md','when service autostart should be disabled',
                ['Identify target','Check state','Skip changes if already disabled'],
                'UnitFileState disabled and inactive','Do not retry same script')
            p=pathlib.Path(tmp)/'disable_linux_service_autostart.md'
            self.assertTrue(p.exists())
            self.assertLess(len(p.read_text()),1400)
            self.assertIn('3. Skip changes',p.read_text())
            agent.save_instruction('disable_linux_service_autostart.md','same category',
                ['Check actual service','Verify result'],'service disabled','avoid assumptions')
            self.assertEqual(len(list(pathlib.Path(tmp).glob('*.md'))),1)
            self.assertIn('Check actual service',p.read_text())

    def test_retrieve_relevant_instruction_only(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agent,'INSTRUCTIONS',pathlib.Path(tmp)):
            p=pathlib.Path(tmp)
            (p/'disable_autostart.md').write_text('Check systemd state')
            (p/'other_task.md').write_text('UNRELATED PRIVATE CONTENT')
            with mock.patch.object(agent,'ask',return_value='["disable_autostart.md"]'):
                text=agent.instruction_context('Disable a service')
            self.assertIn('Check systemd state',text)
            self.assertNotIn('UNRELATED',text)

if __name__=='__main__':
    unittest.main()
