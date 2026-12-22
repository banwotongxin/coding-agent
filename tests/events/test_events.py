import json
import tempfile
import unittest
from pathlib import Path

from jitcode.events import CostTracker, EventBus, TraceRecorder


class EventsTest(unittest.TestCase):
    def test_bus_subscribe_wildcard_unsubscribe_and_error_isolation(self):
        bus = EventBus()
        seen = []
        wild = []

        def bad(_event):
            raise RuntimeError('boom')

        unsub = bus.subscribe('tool.started', lambda e: seen.append(e.params['name']))
        bus.subscribe('tool.started', bad)
        bus.subscribe('*', lambda e: wild.append(e.name))

        bus.publish('tool.started', name='read_file')
        unsub()
        bus.as_emit()('tool.started', name='search')

        self.assertEqual(seen, ['read_file'])
        self.assertEqual(wild, ['tool.started', 'tool.started'])
        self.assertEqual(len(bus.errors), 2)
        self.assertEqual(bus.errors[0][0], 'tool.started')

    def test_cost_tracker_summarizes_tokens_tools_and_cost(self):
        bus = EventBus()
        tracker = CostTracker(cost_total_per_1m=2.0)
        tracker.attach(bus)

        bus.publish('session.started', session_id='s1')
        bus.publish('usage', tokens=500000)
        bus.publish('tool.completed', name='read_file', ok=True)
        bus.publish('tool.completed', name='edit_file', ok=False)
        bus.publish('task.completed', text='done')

        summary = tracker.summary()
        self.assertEqual(summary['total_tokens'], 500000)
        self.assertEqual(summary['tool_calls'], 2)
        self.assertEqual(summary['tool_failures'], 1)
        self.assertEqual(summary['estimated_cost'], 1.0)
        self.assertIsNotNone(summary['elapsed_seconds'])

    def test_cost_tracker_prefers_split_input_output_pricing(self):
        bus = EventBus()
        tracker = CostTracker(cost_input_per_1m=1.0, cost_output_per_1m=4.0, cost_total_per_1m=10.0)
        tracker.attach(bus)
        bus.publish('usage', tokens=2000000, prompt_tokens=1000000, completion_tokens=500000)
        self.assertEqual(tracker.estimate_cost(), 3.0)

    def test_trace_recorder_writes_jsonl_and_tracks_session_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus()
            with TraceRecorder.in_directory(Path(tmp), project='proj1') as recorder:
                recorder.attach(bus)
                bus.publish('session.started', session_id='abc123')
                bus.publish('tool.completed', name='read_file', ok=True)
                path = recorder.path

            lines = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]['session_id'], 'abc123')
            self.assertEqual(lines[0]['project'], 'proj1')
            self.assertEqual(lines[1]['event'], 'tool.completed')
            self.assertEqual(lines[1]['session_id'], 'abc123')


if __name__ == '__main__':
    unittest.main()
