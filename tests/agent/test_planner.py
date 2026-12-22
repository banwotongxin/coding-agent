import unittest

from jitcode.agent.planner import MAX_ITEMS, Plan


def items(*pairs):
    return [{'title': t, 'status': s} for t, s in pairs]


class PlanTest(unittest.TestCase):
    def test_update_and_render(self):
        plan = Plan()
        text = plan.update({'items': items(('读代码', 'done'), ('改代码', 'in_progress'),
                                           ('跑测试', 'pending'), ('写文档', 'skipped'))})
        self.assertIn('计划已更新', text)
        self.assertEqual(plan.render(), '1. [x] 读代码\n2. [>] 改代码\n3. [ ] 跑测试\n4. [-] 写文档')
        self.assertEqual([i['title'] for i in plan.open], ['改代码', '跑测试'])

    def test_title_whitespace_is_normalized(self):
        plan = Plan(items(('  多行\n标题  ', 'pending')))
        self.assertEqual(plan.items[0]['title'], '多行 标题')

    def test_rejects_invalid_plans(self):
        bad = [
            {'items': []},
            {'items': items(*[('x', 'pending')] * (MAX_ITEMS + 1))},
            {'items': items(('a', 'in_progress'), ('b', 'in_progress'))},
            {'items': items(('a', 'running'))},
            {'items': items(('  ', 'pending'))},
            {'items': [{'title': 'a', 'status': 'pending', 'extra': 1}]},
            {'items': ['a']},
            {'items': items(('a', 'pending')), 'note': 'x'},
            {'items': items(('x' * 201, 'pending'))},
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Plan().update(args)

    def test_failed_update_keeps_previous_plan(self):
        plan = Plan(items(('a', 'pending')))
        with self.assertRaises(ValueError):
            plan.update({'items': items(('b', 'bogus'))})
        self.assertEqual(plan.items[0]['title'], 'a')

    def test_from_data_tolerates_corruption(self):
        self.assertEqual(Plan.from_data(None).items, [])
        self.assertEqual(Plan.from_data('garbage').items, [])
        self.assertEqual(Plan.from_data([{'title': 'a'}]).items, [])
        self.assertEqual(Plan.from_data(items(('a', 'done'))).to_data(), items(('a', 'done')))


if __name__ == '__main__':
    unittest.main()
