import json
import sys

import numpy as np
import pytest

from hasta import config
from hasta.actions import Action, Executor, keys, parse
from hasta.pointer import OneEuro, Pointer
from hasta.voice.brain import phrasebook, to_reply, understand
from hasta.voice.listen import choose, heard_wake


class TestActions:
    @pytest.mark.parametrize(
        "spec, kind",
        [("key:ctrl+shift+t", "key"), ("type:hello there", "type"), ("click", "click"),
         ("scroll:-3", "scroll"), ("media:PlayPause", "media"), ("open:https://x.org", "open"),
         ("app:Spotify", "app"), ("pointer", "pointer"), ("say:hi", "say")],
    )  # fmt: skip
    def test_parses(self, spec, kind):
        assert parse(spec).kind == kind

    @pytest.mark.parametrize("spec", ["fly", "key:", "key:ctrl+banana", "media:louder", "scroll:lots", "say"])
    def test_rejects(self, spec):
        with pytest.raises(ValueError):
            parse(spec)

    def test_mod_is_cmd_on_mac_ctrl_elsewhere(self):
        assert keys("mod+c") == ["cmd" if sys.platform == "darwin" else "ctrl", "c"]

    def test_dry_run_and_shell_off(self):
        log = []
        said = []
        ex = Executor(dry_run=True, log=log.append, say=said.append)
        ex.run(parse("key:mod+c"))
        ex.run(parse("say:hello"))
        ex.run(parse("shell:rm -rf /"))
        assert log[0] == "[dry run] key:mod+c" and said == ["hello"]
        assert "shell actions are off" in log[1]


class TestConfig:
    def test_defaults_and_saved_values_merge(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"voice": {"wake_word": True}, "hands": 2}))
        cfg = config.load(path)
        assert cfg["hands"] == 2 and cfg["voice"]["wake_word"] is True
        assert cfg["voice"]["wake_phrase"] == "hey lantern"  # untouched defaults stay
        assert cfg["bindings"]["point"] == "pointer"

    def test_default_bindings_are_valid(self):
        assert config.check_bindings(config.default_bindings()) == []

    def test_bad_bindings_are_explained(self):
        problems = config.check_bindings({"fist:wiggle": "click", "open": "explode"})
        assert len(problems) == 2

    def test_save_roundtrip(self, tmp_path):
        cfg = config.load(tmp_path / "c.json")
        cfg["camera"] = 1
        config.save(cfg, tmp_path / "c.json")
        assert config.load(tmp_path / "c.json")["camera"] == 1


class TestPointer:
    def test_filter_settles_on_still_input(self):
        f = OneEuro()
        out = [f(np.array([1.0, 1.0]) + np.random.default_rng(i).normal(0, 0.01, 2), i / 30) for i in range(60)]
        assert np.std(np.array(out[30:]), axis=0).max() < 0.01

    def test_pinch_presses_and_releases_with_hysteresis(self):
        p = Pointer()
        a = np.array([0.5, 0.5])
        assert p.update(a, 0.2, 0.8, 0.0).press is False
        assert p.update(a, 0.2, 0.3, 0.1).press is True
        assert p.update(a, 0.2, 0.45, 0.2).release is False  # between the thresholds: still held
        assert p.update(a, 0.2, 0.6, 0.3).release is True

    def test_moves_further_when_faster(self):
        slow, fast = Pointer(), Pointer()
        slow.update(np.array([0.5, 0.5]), 0.2, 1, 0.0)
        fast.update(np.array([0.5, 0.5]), 0.2, 1, 0.0)
        s = slow.update(np.array([0.505, 0.5]), 0.2, 1, 1 / 30).move
        f = fast.update(np.array([0.56, 0.5]), 0.2, 1, 1 / 30).move
        assert s and f and f[0] / 0.06 > s[0] / 0.005


class TestVoice:
    @pytest.mark.parametrize(
        "said, action",
        [("next slide", "key:right"), ("please skip this song", "media:next"),
         ("volume up", "volume:up"), ("open spotify", "app:Spotify"),
         ("go to github dot com", "open:https://github.com"), ("scroll down", "scroll:down"),
         ("copy that", "key:mod+c"), ("type hello world", "type:hello world")],
    )  # fmt: skip
    def test_everyday_commands(self, said, action):
        reply = understand(said)
        assert reply is not None and str(reply.action) == action

    def test_controls_and_chat_fallthrough(self):
        assert understand("stop watching").control == "pause"
        assert understand("resume").control == "resume"
        assert understand("what's the capital of peru") is None

    def test_trained_gesture_names_can_be_said(self):
        assert str(understand("thumbs up", {"thumbs-up": "key:enter"}).action) == "key:enter"

    def test_chat_replies_only_keep_safe_actions(self):
        ok = to_reply(json.dumps({"say": "Done.", "action": "media:next"}))
        assert ok.say == "Done." and ok.action == Action("media", "next")
        assert to_reply(json.dumps({"say": "x", "action": "shell:rm -rf ~"})).action is None
        assert to_reply(json.dumps({"say": "x", "action": "pause"})).action is None
        assert to_reply(json.dumps({"say": "x", "action": "open:/etc/passwd"})).action is None
        assert to_reply("not json").say == "not json"

    @pytest.mark.parametrize(
        "text, rest",
        [("hey lantern open spotify", "open spotify"), ("the lantern next slide", "next slide"),
         ("hey lantern", ""), ("hello there", None), ("lantern play", "play")],
    )  # fmt: skip
    def test_wake_phrase(self, text, rest):
        assert heard_wake(text, "hey lantern") == rest

    def test_phrasebook_wins_only_when_it_heard_a_whole_phrase(self):
        book = set(phrasebook({"spotify": "Spotify"}, ["thumbs-up"]))
        assert {"open spotify", "next slide", "thumbs up"} <= book
        assert choose("open spotify", "have been spotted fi", book) == "open spotify"
        assert choose("next slide play is", "next slide please", book) == "next slide please"
        assert choose("[unk]", "what is the tallest mountain", book) == "what is the tallest mountain"

    def test_open_finds_installed_apps_even_misheard(self):
        apps = {"spotify": "Spotify", "visual studio code": "Visual Studio Code"}
        assert str(understand("open spot a fy", apps=apps).action) == "app:Spotify"
        assert str(understand("open visual studio code", apps=apps).action) == "app:Visual Studio Code"
        reply = understand("open photoshop", apps=apps)
        assert reply.action is None and "can't find" in reply.say
