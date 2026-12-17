"""The parts that decide what is right and wrong, checked without any model.

    docker compose run --rm lab python -m unittest
"""

import json
import unittest

from jinja2 import Environment
from jinja2.sandbox import ImmutableSandboxedEnvironment

from request_parser.labels import read, slots_of, to_json
from request_parser.nearest import Nearest
from request_parser.prompt import CHAT_TEMPLATE, for_the_base_model, ours
from request_parser.score import by_language, score
from request_parser.train import ROOM, batches


def row(language, intent, slots, said):
    found = read(said)
    return {"language": language, "intent": intent, "slots": slots, "said_intent": found[0], "said_slots": found[1], "clean": found[2]}


class Labels(unittest.TestCase):
    def test_details_are_read_in_the_three_languages(self):
        self.assertEqual(slots_of("wake me up at [time : nine am] on [date : friday]"), {"time": ["nine am"], "date": ["friday"]})
        self.assertEqual(slots_of("réveille-moi à [time : neuf heures] [date : vendredi]"), {"time": ["neuf heures"], "date": ["vendredi"]})
        self.assertEqual(slots_of("[date : 星期五] [time : 早上九點] 叫我起床"), {"date": ["星期五"], "time": ["早上九點"]})

    def test_the_same_detail_twice_keeps_both_in_order(self):
        self.assertEqual(slots_of("meet [person : john] and [person : mary]"), {"person": ["john", "mary"]})

    def test_accents_and_chinese_are_written_as_they_are(self):
        self.assertEqual(to_json("alarm_set", {"date": ["星期五"]}), '{"intent": "alarm_set", "slots": {"date": ["星期五"]}}')


class Reading(unittest.TestCase):
    def test_clean_answer(self):
        self.assertEqual(read('{"intent": "alarm_set", "slots": {"date": ["friday"]}}'), ("alarm_set", {"date": ["friday"]}, True))

    def test_wrapping_is_forgiven_but_not_called_clean(self):
        wrapped = 'Here it is:\n```json\n{"intent": "alarm_set", "slots": {"date": "friday"}}\n```'
        self.assertEqual(read(wrapped), ("alarm_set", {"date": ["friday"]}, False))

    def test_nonsense_is_an_empty_answer(self):
        for text in ("", "alarm", "{", "[1, 2]", '{"intent": null}'):
            intent, slots, clean = read(text)
            self.assertEqual((intent, slots, clean), ("", {}, False), text)


class Scores(unittest.TestCase):
    def test_every_figure(self):
        rows = [
            row("en", "alarm_set", {"date": ["friday"], "time": ["nine am"]}, '{"intent": "alarm_set", "slots": {"date": ["friday"], "time": ["nine am"]}}'),
            row("en", "alarm_set", {"date": ["friday"], "time": ["nine am"]}, '{"intent": "alarm_set", "slots": {"date": ["friday"]}}'),
            row("en", "play_music", {}, '{"intent": "alarm_set", "slots": {}}'),
            row("en", "play_music", {}, "sorry"),
        ]
        found = score(rows)
        self.assertEqual(found["intent"], 50.0)   # 2 of 4
        self.assertEqual(found["whole"], 25.0)    # 1 of 4
        self.assertEqual(found["slots"], 85.7)    # 3 right; 3 said, 4 true: 2*3/7
        self.assertEqual(found["unusable"], 25.0)

    def test_spaces_and_capitals_do_not_count(self):
        rows = [row("zh", "alarm_set", {"time": ["早上 九點"]}, '{"intent": "alarm_set", "slots": {"time": ["早上九點"]}}'),
                row("fr", "alarm_set", {"date": ["vendredi"]}, '{"intent": "alarm_set", "slots": {"date": ["Vendredi"]}}')]
        self.assertEqual(by_language(rows)["all"]["whole"], 100.0)

    def test_the_right_words_under_the_wrong_name_are_wrong(self):
        self.assertEqual(score([row("en", "a", {"date": ["friday"]}, '{"intent": "a", "slots": {"time": ["friday"]}}')])["slots"], 0.0)


class Prompts(unittest.TestCase):
    def test_the_published_template_says_what_training_said(self):
        usual = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)  # as transformers sets it
        for tool in (Environment(), usual):
            template = tool.from_string(CHAT_TEMPLATE)
            for request in ("wake me up", "réveille-moi à 9 h", "  叫我起床 ", 'say "hello"'):
                self.assertEqual(template.render(messages=[{"role": "user", "content": request}]), ours(request))

    def test_the_base_model_gets_every_name_and_the_examples(self):
        example = {"request": "réveille-moi", "intent": "alarm_set", "slots": {}}
        messages = for_the_base_model("wake me", ["alarm_set", "play_music"], ["date", "time"], [example])
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertIn("alarm_set, play_music", messages[0]["content"])
        self.assertEqual(json.loads(messages[2]["content"]), {"intent": "alarm_set", "slots": {}})


class Helpers(unittest.TestCase):
    def test_the_closest_example_comes_last(self):
        rows = [{"request": r} for r in ("play some jazz", "what is the weather in paris", "wake me up at nine")]
        self.assertEqual(Nearest(rows).to("wake me up at eight", 2)[-1]["request"], "wake me up at nine")

    def test_batches_hold_every_request_once_and_never_overflow(self):
        import random

        lengths = [random.Random(i).randint(20, 400) for i in range(1000)]
        found = batches(lengths, 16, random.Random(1))
        self.assertEqual(sorted(i for part in found for i in part), list(range(1000)))
        self.assertTrue(all(len(part) <= 16 and len(part) * max(lengths[i] for i in part) <= ROOM for part in found))


if __name__ == "__main__":
    unittest.main()
