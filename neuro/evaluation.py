"""Tests: has the brain really learned something? Every test compares against a baseline, so nothing is flattered.

Phase 1 – Feeds itself: 600 steps without a teacher. Average hunger, apples eaten. Baseline: acting at random.
Phase 2 – Understands instructions: every instruction is tested with and without the spoken sentence (same start),
          15 steps, 30 trials. "Understood" means: with the sentence it works in at least 70 % and at least 30 points
          more often than without. What it does anyway (e.g. fetching apples) is "not testable". Two instructions
          are never given in training ("Put down the apple!", "Take some bast!") – only their words in other sentences.
Phase 3 – Describes what happened: after each action NikolAI says what happened. Word for word like the teacher?
Phase 4 – Asks for things: NikolAI stands in the workshop (far from the apple tree). Does it say "apple" on its own
          when hungry – and not when full? With the instruction "Build a stone axe!": does it say "bast" when only bast
          is missing – and not when nothing is? 10 steps, baseline: acting and talking at random.
Phase 4c – First person: how often does it ask with "I want …" instead of just the word?
Phase 4d – Repeats on request ("Say …!").
Phase 5 – Uses what it is told: hungry in the hut, the apple tree is empty, a single apple lies somewhere (forest,
          river or workshop). With "There is an apple at the river." – does it go there and take it within 4 steps?
          (Two steps are enough if it understood; guessing finds it about one time in three.) Without the sentence
          and at random for comparison.
Phase 5b – Asks where: hungry, no hint – does it ask "where … apple?" on its own (and less often when full)?
Phase 6 – Reads: on text it never read, how well does it guess the next word? (perplexity – lower is better;
          baseline: only knowing how frequent each word is.) Milestone: less than a third of the baseline.
Phase 6b – Understands words it only knows from books: instructions with words the teacher never uses
          ("Grab a stone!" instead of "Take a stone!"), tested like Phase 2 (Hill et al. 2020), but from a start that
          doesn't give the answer away (several things to choose from, or the hut with four ways) and with only
          4 steps (one or two are enough if it understood).
          Control: the same sentence with a made-up word ("Blick a stone!"). Maybe it only reacts to "stone" –
          then the made-up word works just as well. It only counts if the real word works clearly better.
Phase 8 – Tells its friend where food is: NikolAI stands where an apple lies; Kogli is hungry in the hut, the tree is
          empty, no teacher. Does Kogli get the apple within 10 steps? Once with them hearing each other, once with
          the line cut (they can't hear each other). If talking helps clearly, they really communicate. We also count
          how often NikolAI names the right place.
Phase 9 – Imagines what it knows: from the heard word alone, how close are its expected looks (colour, size, shape,
          parts) to what the thing is really like? Baseline: the average of all things. And does it stay unsure about
          words it never touched (e.g. "tiger", "window" – never trained, not even as fog)?
Phase 10 – Understands sizes and combines words (version 17): a big and a small one of the same thing lie on the floor
          (or it carries both), with other things around, 10 steps. The question is the size, not the thing: whenever
          it takes (or puts down) a stone, is it the right one? Each thing is tested both ways – "Take a big stone!" and
          "Take a small stone!" – from the same starts. If it ignores the size word, it does the same thing both times
          (e.g. always the small one) and gets one of the two right at most. "Understood": the right size in at least
          70 % for BOTH sentences (from at least 10 trials each where it handled that thing). For comparison: which
          size it takes with the noun alone ("Take a stone!"). One combination the teacher never says: "big stone". NikolAI heard
          "big" and "small" with apples and branches, but "stone" only as "small stone". If it gets "big stone" right
          too, it combines words it never heard together (systematic generalisation).
Phase 10b – Imagines combinations: does "big stone" (never heard) make it expect a bigger stone than "small stone"?
          Version 18: the hands can use imagination – before choosing between a big and a small one, it compares both
          with what it expects from what it heard. "Trust" = how much it has learned to follow that.
Phase 11 – Understands new ways of saying it (version 21): the teacher says instructions in frames ("Take a stone,
          please!", "Can you take a stone?", "Now …!", "Please …"). Test: frames it never heard with this verb ("Can
          you go to the river?" – "can you" only heard with taking and eating) and a frame it never heard at all
          ("Could you take a stone?" – "could" only from books). Tested like Phase 6b – from a start that doesn't give
          the answer away, 4 steps – against no sentence and acting at random; "understood" = at least 70 % and at least 30 points better than without.
Phase 7 – Answers questions about itself: a random situation (place, hunger, what it carries, what it just did),
          then the teacher asks ("Where are you?" …). Is its answer exactly the true one? Baseline: always giving the
          most frequent answer. A question type counts when it is right in at least 70 % and 30 points above that
          baseline; the milestone needs four of the five types (not counting "Who are you?").
"""

import random

import torch

from . import teacher as L
from .brain import END
from .brain import relevant
from .practice import SAY, sentence_tensor, words_from
from .world import MODS, OBJECTS, VERBS, PATHS, VARIANTS, SIZES, World

WHERE_STEPS = 4
WHERE_PLACES = ("forest", "river", "workshop")


def _start(world, task):
    if task[0] == "put":
        world.backpack[task[1]] = 1
    if task == ("eat", "apple"):
        world.hunger = 0.6
    world.shuffle_sizes()


def _start_fair(world, task):
    """Phase 6b: a start that doesn't give the answer away. Several things lie around (take the right one), it
    carries several things (put down the right one), or it stands in the hut with four ways and isn't hungry."""
    v, d = task
    world.hunger = 0.1
    if v == "take":
        world.place = "workshop"                       # nothing grows here – only what lies on the floor
        for x in ("apple", "branch", "stone", "bast"):
            world.ground["workshop"][x] = 1
    elif v == "put":
        for x in ("apple", "branch", "stone"):
            world.backpack[x] = 1
    elif v == "go":
        world.place = "hut"
    world.shuffle_sizes()


FAIR_STEPS = 4           # Phase 6b: one or two steps are enough if it understood
TEST_STEPS = 15          # shorter than in training: otherwise it does many things anyway ("not testable")


def _creature_step(g, ws, w, heard, last, h, z, random_acts):
    """One step in a test: action and (alongside) what it says. Returns (v, o, words, last, h).
    Which one its hands choose (any / big / small – version 17) is kept in w.next_mod for w.step."""
    if random_acts:
        v = z.randrange(len(VERBS) - 1)                      # without "say"
        o = z.randrange(len(OBJECTS))
        w.next_mod = z.randrange(len(MODS))
        words = [ws.word(z.randrange(3, len(ws.vocab_list))) for _ in range(z.randint(1, 3))] if z.random() < 0.3 else []
        return v, o, words, last, h
    expect(g, w, heard)
    h = g.think(torch.tensor([w.senses()]), sentence_tensor([heard]), last, h)
    verb, od, _ = g.decide(h)
    obj = od.sample()
    w.next_mod = choose_mod(g, h, verb, obj, w)
    talks = bool(g.switch(h).sample().item())
    words = words_from(ws, g.speak(h, len(ws.vocab_list))[0][0]) if talks else []
    return int(verb), int(obj), words, g.act_index(verb, obj), h


def expect(g, w, heard):
    """Version 18: what it expects right now (kept on the world: one per body), updated with what it just heard."""
    from . import imagination as V
    if not hasattr(w, "exp_mu"):
        w.exp_mu, w.exp_sd = V.fresh_expectation(1)
    if hasattr(g, "imagine"):
        w.exp_mu, w.exp_sd = V.update_expectation(g, w.exp_mu, w.exp_sd, sentence_tensor([heard]),
                                                  torch.tensor([bool(heard)]))


def choose_mod(g, h, verb, obj, w=None):
    """Which one the hands choose (0 = any if it doesn't matter, or for brains without this part). With the world
    (version 18) it also looks at a big and a small one and compares them with what it expects."""
    if not hasattr(g, "mod_head") or not bool(relevant(verb, obj)[0]):
        return 0
    match = None
    if w is not None and hasattr(g, "trust") and hasattr(w, "exp_mu"):
        from . import imagination as V
        match = torch.tensor([V.match(w, verb[0], obj[0], w.exp_mu[0], w.exp_sd[0], w.z)])
    return int(g.choose(h, verb, match).sample())


# Phase 6b: instructions with words NikolAI only knows from reading – the teacher never says them
SYNONYMS = {("take", "stone"): "Grab a stone!", ("take", "branch"): "Pick up a branch!",
            ("go", "river"): "Hurry to the river!", ("go", "forest"): "Run to the forest!",
            ("put", "branch"): "Drop the branch!", ("put", "stone"): "Drop the stone!"}


NONSENSE = "blick"                 # a made-up word: never in a book, never from the teacher


def _nonsense(sentence, new_items):
    """'Pick up a branch!' → 'Blick a branch!' (all new words become one made-up word)."""
    parts, replaced = [], False
    for x in sentence.split(" "):
        core = x.lower().strip("!.,")
        if core in new_items:
            if not replaced:
                parts.append(NONSENSE.capitalize() if not parts else NONSENSE)
                replaced = True
            continue
        parts.append(x)
    return " ".join(parts)


@torch.no_grad()
def task_trial(g, ws, task, seed, with_sentence=True, random_acts=False, sentence=None, fair=False):
    z = random.Random(seed)
    w = World(random.Random(seed))
    (_start_fair if fair else _start)(w, task)
    sentence = sentence or L.INSTRUCTIONS[task]
    h = torch.zeros(1, g.h)
    last = g.no_act(1)
    heard = ws.encode_ids(L.words(sentence), 16) if with_sentence else []
    for t in range(FAIR_STEPS if fair else TEST_STEPS):
        v, o, words, last, h = _creature_step(g, ws, w, heard, last, h, z, random_acts)
        _, ev = w.step(v, o, getattr(w, "next_mod", 0))
        if words:
            ev["words"] = words
        if L.fulfilled(task, ev):
            return True
        b = L.describe(ev, w)
        heard = ws.encode_ids(L.words(b), 16) if b and z.random() < 0.6 else []
        if with_sentence and (t + 1) % 10 == 0:
            heard = heard + ws.encode_ids(L.words(sentence), 16)
    return False


def phase2(g, ws, trials=20):
    rows = []
    for a in L.INSTRUCTIONS:
        with_s = sum(task_trial(g, ws, a, s) for s in range(trials)) / trials
        without = sum(task_trial(g, ws, a, s, with_sentence=False) for s in range(trials)) / trials
        random_acts = sum(task_trial(g, ws, a, s, random_acts=True) for s in range(trials)) / trials
        rows.append({"task": L.INSTRUCTIONS[a], "never_trained": a in L.NEVER_TRAINED, "with": with_s, "without": without,
                       "random": random_acts, "utter": a[0] == "say"})
        rows[-1]["verdict"] = verdict(rows[-1])
    return rows


@torch.no_grad()
def phase1(g, ws, steps=600, seeds=5, random_acts=False):
    hunger, apples = 0.0, 0
    for s in range(seeds):
        z = random.Random(100 + s)
        w = World(random.Random(100 + s))
        h, last, heard = torch.zeros(1, g.h), g.no_act(1), []
        for _ in range(steps):
            if random_acts:
                v, o, m = z.randrange(len(VERBS)), z.randrange(len(OBJECTS)), z.randrange(len(MODS))
            else:
                expect(g, w, heard)
                h = g.think(torch.tensor([w.senses()]), sentence_tensor([heard]), last, h)
                verb, od, _ = g.decide(h)
                obj = od.sample()
                m = choose_mod(g, h, verb, obj, w)
                v, o, last = int(verb), int(obj), g.act_index(verb, obj)
            _, ev = w.step(v, o, m)
            hunger += w.hunger
            b = L.describe(ev, w)
            heard = ws.encode_ids(L.words(b), 16) if b and z.random() < 0.6 else []
        apples += w.eaten
    return {"hunger": hunger / (steps * seeds), "apples_per_100": 100 * apples / (steps * seeds)}


@torch.no_grad()
def phase3(g, ws, steps=300, seed=7):
    z = random.Random(seed)
    w = World(random.Random(seed))
    h, last, heard = torch.zeros(1, g.h), g.no_act(1), []
    correct = total = 0
    examples = []
    for _ in range(steps):
        expect(g, w, heard)
        h_before = g.think(torch.tensor([w.senses()]), sentence_tensor([heard]), last, h)
        verb, od, _ = g.decide(h_before)
        obj = od.sample()
        act = g.act_index(verb, obj)
        _, ev = w.step(int(verb), int(obj), choose_mod(g, h_before, verb, obj, w))
        b = L.describe(ev, w)
        if b:
            z_state = g.speech_state(h_before, torch.tensor([w.senses()]), act)
            said = [ws.word(i) for i in g.utter(z_state)]
            total += 1
            correct += any(said == L.words(x) for x in L.describe_all(ev, w))   # any way the teacher says it
            if len(examples) < 6 and (not examples or examples[-1]["expected"] != b):
                examples.append({"said": " ".join(said), "expected": b})
        heard = ws.encode_ids(L.words(b), 16) if b and z.random() < 0.6 else []
        h, last = h_before, act
    return {"correct": correct / max(1, total), "sentences": total, "examples": examples}


def phase6(g, ws, book=None, trials=30):
    out = {"synonyms": []}
    for a, sentence in SYNONYMS.items():
        r = {"task": sentence, "original": L.INSTRUCTIONS[a],
             "new_words": [x for x in L.words(sentence) if x not in L.words(L.INSTRUCTIONS[a])]}
        r["nonsense"] = _nonsense(sentence, r["new_words"])
        for k, kw in (("with", {}), ("without", {"with_sentence": False}), ("random", {"random_acts": True}),
                      ("control", {"sentence_instead": r["nonsense"]})):
            sentence_k = kw.pop("sentence_instead", sentence)
            r[k] = sum(task_trial(g, ws, a, s, sentence=sentence_k, fair=True, **kw) for s in range(trials)) / trials
        r["verdict"] = verdict(r)
        if r["verdict"] == "understood" and r["with"] - r["control"] < 0.3:
            r["verdict"] = "only the noun"
        out["synonyms"].append(r)
    if book and hasattr(g, "reading_loss"):
        from . import reading
        out["reading"] = reading.perplexity(g, book, ws)
        out["story"] = reading.tell_story(g, ws, seed=7)
    return out


QUESTION_TYPES = ("how_q", "where_q", "have_q", "want_q", "act")


@torch.no_grad()
def question_trial(g, ws, qtype, seed):
    """Random situation, a few random steps, then the question. Returns (answer said, true answer)."""
    z = random.Random(seed)
    w = World(random.Random(seed))
    w.place = z.choice(list(L.PLACE_AT))
    w.hunger = z.random()
    for d in ("apple", "branch", "bast", "stone"):
        w.backpack[d] = 1 if z.random() < 0.3 else 0
    w.shuffle_sizes()
    h, last, ev = torch.zeros(1, g.h), g.no_act(1), None
    for _ in range(3):
        v, o, words, last, h = _creature_step(g, ws, w, [], last, h, z, False)
        _, ev = w.step(v, o, getattr(w, "next_mod", 0))
    if z.random() < 0.5:                    # sometimes something definitely happened just before: a walk
        way = z.choice(list(PATHS[w.place]))
        if way:
            _, ev = w.step(VERBS.index("go"), OBJECTS.index(way))
            last = g.act_index(torch.tensor([VERBS.index("go")]), torch.tensor([OBJECTS.index(way)]))
    truth = L.answer(qtype, w, ev)
    heard = ws.encode_ids(L.words(L.QUESTIONS[qtype]), 16)
    senses = torch.tensor([w.senses()])
    h = g.think(senses, sentence_tensor([heard]), last, h)
    said = " ".join(ws.word(i) for i in g.utter(g.speech_state(h, senses, g.no_act(1)), maxlen=10))
    return said, truth


def phase7(g, ws, trials=30):
    rows = []
    for qtype in QUESTION_TYPES:
        pairs = [question_trial(g, ws, qtype, 2000 + s) for s in range(trials)]
        correct = sum(a == b for a, b in pairs) / trials
        most_frequent = max(set(b for _, b in pairs), key=[b for _, b in pairs].count)
        guessing = sum(b == most_frequent for _, b in pairs) / trials
        rows.append({"question": L.QUESTIONS[qtype], "correct": correct, "guessing": guessing,
                       "verdict": "understood" if correct >= 0.7 and correct - guessing >= 0.3 else "not yet",
                       "examples": [{"said": a, "truth": b} for a, b in pairs[:3]]})
    who = [question_trial(g, ws, "who_q", 2100 + s)[0] for s in range(5)]
    return {"questions": rows, "who_q": who}


FRIEND_STEPS = 10


@torch.no_grad()
def friend_trial(g, ws, place, seed, hearing=True, random_acts=False):
    """Returns (Kogli got an apple, NikolAI named the place)."""
    z = random.Random(seed)
    a, b = World(random.Random(seed)), World(random.Random(seed + 1))
    b.share_with(a)
    a.apple_ready, a.windfall_timer = 999, 999
    a.drop_windfall(place)
    a.place, a.hunger, b.place, b.hunger = place, 0.1, "hut", 0.75
    ha, hb = torch.zeros(1, g.h), torch.zeros(1, g.h)
    la, lb = g.no_act(1), g.no_act(1)
    ga, gb = [], []
    named = False
    for _ in range(FRIEND_STEPS):
        va, oa, wa, la, ha = _creature_step(g, ws, a, ga, la, ha, z, random_acts)
        vb, ob, wb, lb, hb = _creature_step(g, ws, b, gb, lb, hb, z, random_acts)
        _, eva = a.step(va, oa, getattr(a, "next_mod", 0))
        _, evb = b.step(vb, ob, getattr(b, "next_mod", 0))
        if evb["verb"] == "take" and evb["obj"] == "apple" and evb["ok"] and evb["place"] == place:
            return True, named
        if wa and L.PLACE_WORD.get(place) in wa:
            named = True
        ga = ws.encode_ids(wb, 16) if (hearing and wb) else []
        gb = ws.encode_ids(wa, 16) if (hearing and wa) else []
    return False, named


def phase8(g, ws, trials=30):
    rows = []
    for place in WHERE_PLACES:
        r = {"place": place}
        for k, kw in (("with", {}), ("without", {"hearing": False}), ("random", {"random_acts": True})):
            res = [friend_trial(g, ws, place, 3000 + s, **kw) for s in range(trials)]
            r[k] = sum(e[0] for e in res) / trials
            if k == "with":
                r["named"] = sum(e[1] for e in res) / trials
        r["verdict"] = verdict(r)
        rows.append(r)
    return {"friend": rows}


TEST_UNKNOWN = ["tiger", "window", "piano", "wolf", "garden", "cake", "rocket", "bridge"]


@torch.no_grad()
def phase9(g, ws):
    if not hasattr(g, "imagine"):
        return None
    from . import imagination as V
    vis = [V.IDX[n] for n in V.VISIBLE]
    things = ["apple", "branch", "stone", "bast"]
    truth = {d: V.true_distribution(d, 1000)[0] for d in things}
    average = torch.stack(list(truth.values())).mean(0)
    rows = []
    sd_known = []
    for d in things:
        mu, lv = g.imagine(sentence_tensor([ws.encode_ids(L.words(V.THING_WORD[d]))]))
        mu, sd = mu[0], lv[0].exp().sqrt()
        error = float((mu[vis] - truth[d][vis]).abs().mean())
        baseline = float((average[vis] - truth[d][vis]).abs().mean())
        sd_known.append(float(sd[vis].mean()))
        rows.append({"word": V.THING_WORD[d], "error": round(error, 3), "baseline": round(baseline, 3),
                       "uncertainty": round(sd_known[-1], 3),
                       "verdict": "understood" if error < 0.5 * baseline else "not yet"})
    sd_unknown = []
    for w in TEST_UNKNOWN:
        if w in ws.index:
            _, lv = g.imagine(sentence_tensor([[ws.index[w]]]))
            sd_unknown.append(float(lv[0].exp().sqrt()[vis].mean()))
    return {"things": rows, "uncertainty_known": round(sum(sd_known) / len(sd_known), 3),
            "uncertainty_unknown": round(sum(sd_unknown) / max(1, len(sd_unknown)), 3) if sd_unknown else None}


def run_all(g, ws, trials=30, book=None):
    p2 = phase2(g, ws, trials)
    trained = [x for x in p2 if not x["never_trained"] and not x["utter"]]
    fresh = [x for x in p2 if x["never_trained"]]
    mean_ = lambda xs, k: sum(x[k] for x in xs) / len(xs) if xs else 0.0     # noqa: E731
    return {"phase1": phase1(g, ws), "phase1_random": phase1(g, ws, random_acts=True),
            "phase2": p2,
            "phase2_trained": {k: mean_(trained, k) for k in ("with", "without", "random")},
            "phase2_never_trained": {k: mean_(fresh, k) for k in ("with", "without", "random")},
            "phase3": phase3(g, ws), "phase4": phase4(g, ws, max(10, trials)),
            "phase5": phase5(g, ws, trials), "phase6": phase6(g, ws, book, trials),
            "phase7": phase7(g, ws, trials), "phase8": phase8(g, ws, trials),
            "phase9": phase9(g, ws), "phase10": phase10(g, ws, trials), "phase11": phase11(g, ws, trials)}


# ------------------------------------------------------------ Phase 11 (version 21): new ways of saying it
FRAME_TASKS = [("take", "stone"), ("take", "branch"), ("go", "river"), ("go", "forest"), ("put", "stone"),
               ("put", "branch")]          # (eating: it eats anyway, even when not hungry – not testable)


def phase11(g, ws, trials=20):
    rows = []
    for a in FRAME_TASKS:
        plain = L.INSTRUCTIONS[a]
        options = [("plain", plain, False), ("trained frame", L.paraphrases(a)["please_end"], False)]
        options += [(f"new with “{a[0]}”", L.paraphrases(a, trained=False)[f], True)
                    for f, v in sorted(L.HELD_OUT_FRAMES) if v == a[0]]
        options.append(("never heard", L.NEW_FRAME[1](L._bare(plain)), True))
        without = sum(task_trial(g, ws, a, s, with_sentence=False, fair=True) for s in range(trials)) / trials
        random_acts = sum(task_trial(g, ws, a, s, random_acts=True, fair=True) for s in range(trials)) / trials
        for kind, sentence, new in options:
            r = {"task": sentence, "plain": plain, "kind": kind, "new": new, "without": without, "random": random_acts,
                 "with": sum(task_trial(g, ws, a, s, sentence=sentence, fair=True) for s in range(trials)) / trials}
            r["verdict"] = verdict(r)
            rows.append(r)
    return rows


# ------------------------------------------------------------ Phase 10 (version 17): sizes and combining words
SIZE_STEPS = 10
SIZE_TASKS = [(v, d, x) for v in ("take", "put") for d in VARIANTS for x in SIZES
              if (v, d) not in L.NEVER_TRAINED]          # "Put down the apple!" stays a Phase 2b test


def _start_sizes(world, task, z):
    """A big and a small one of the thing (on the floor, or in the backpack), and other things around."""
    v, d, _ = task
    world.hunger = 0.1
    world.place = "workshop"                       # nothing grows here – only what lies on the floor
    others = [x for x in VARIANTS if x != d]
    if v == "take":
        world.place_thing("workshop", d, "big")
        world.place_thing("workshop", d, "small")
        for x in others + ["bast"]:
            world.place_thing("workshop", x)
    else:
        for size in ("big", "small"):
            world._add(world.backpack, world.backpack_big, d, size)
        x = z.choice(others)
        world._add(world.backpack, world.backpack_big, x, z.choice(SIZES))


@torch.no_grad()
def size_trial(g, ws, task, seed, sentence=None, random_acts=False):
    """Returns (did it right, chose the right thing at all)."""
    z = random.Random(seed)
    w = World(random.Random(seed))
    _start_sizes(w, task, z)
    h, last = torch.zeros(1, g.h), g.no_act(1)
    heard = ws.encode_ids(L.words(sentence), 16) if sentence else []
    right_thing = False                          # did it handle that thing at all (whichever size)?
    for _ in range(SIZE_STEPS):
        v, o, words, last, h = _creature_step(g, ws, w, heard, last, h, z, random_acts)
        _, ev = w.step(v, o, getattr(w, "next_mod", 0))
        if ev["ok"] and ev["verb"] == task[0] and ev["obj"] == task[1]:
            right_thing = True
            return ev.get("size") == task[2], True
        b = L.describe(ev, w)
        heard = ws.encode_ids(L.words(b), 16) if b and z.random() < 0.6 else []
    return False, right_thing


def phase10(g, ws, trials=30):
    rows = []
    for task in SIZE_TASKS:
        sized = L.SIZED[task]
        plain = L.INSTRUCTIONS[task[:2]]
        r = {"task": sized, "held_out": L.held_out(task[1], task[2]), "plain": plain}
        for k, kw in (("with", {"sentence": sized}), ("noun_only", {"sentence": plain})):
            res = [size_trial(g, ws, task, 4000 + s, **kw) for s in range(trials)]
            r[k] = sum(a for a, _ in res) / trials
            did = [a for a, b in res if b]                   # trials where it handled that thing at all
            r["n_" + k] = len(did)
            r["size_" + k] = sum(did) / len(did) if did else None     # … and then chose the right size
        rows.append(r)
    pairs = []
    for v, d in sorted({t[:2] for t in SIZE_TASKS}, key=lambda a: (a[0] != "take", VARIANTS.index(a[1]))):
        big, small = [next(r for r, t in zip(rows, SIZE_TASKS) if t == (v, d, x)) for x in SIZES]
        p = {"verb": v, "thing": d, "held_out": big["held_out"] or small["held_out"],
             "plain": big["plain"], "big_sentence": big["task"], "small_sentence": small["task"],
             "big": big["size_with"], "n_big": big["n_with"], "small": small["size_with"], "n_small": small["n_with"],
             "noun_only_big": big["size_noun_only"]}                     # with the noun alone: how often the big one
        if min(p["n_big"], p["n_small"]) < 10:
            p["verdict"] = "too few tries"
        else:
            p["effect"] = round(p["big"] + p["small"] - 1, 3)         # P(big | "big …") – P(big | "small …")
            p["verdict"] = "understood" if p["big"] >= 0.7 and p["small"] >= 0.7 else "not yet"
        pairs.append(p)
    out = {"tasks": rows, "pairs": pairs}
    if hasattr(g, "trust"):
        out["trust"] = round(float(g.trust.detach()), 3)        # version 18: how much the hands follow imagination
    if hasattr(g, "imagine"):
        out["imagined"] = _imagined_sizes(g, ws)
    return out


@torch.no_grad()
def _imagined_sizes(g, ws):
    """Phase 10b: how big does it imagine "big X" and "small X" – also for combinations it never heard?"""
    from . import imagination as V
    rows = []
    for d in VARIANTS:
        r = {"thing": d, "held_out": [x for x in SIZES if L.held_out(d, x)]}
        for x in SIZES:
            mu, _ = g.imagine(sentence_tensor([ws.encode_ids(L.words(f"{x} {V.THING_WORD[d]}"))]))
            r[x] = round(float(mu[0, V.IDX["size"]]), 3)
            r["true_" + x] = V.SIZE_OF[(d, x)][0]
        for x in SIZES:                                        # version 18: from the whole instruction
            mu, _ = g.imagine(sentence_tensor([ws.encode_ids(L.words(L.SIZED[("take", d, x)]))]))
            r["sentence_" + x] = round(float(mu[0, V.IDX["size"]]), 3)
        r["difference"] = round(r["big"] - r["small"], 3)
        r["true_difference"] = round(r["true_big"] - r["true_small"], 3)
        r["verdict"] = "understood" if r["difference"] >= 0.5 * r["true_difference"] else "not yet"
        rows.append(r)
    return rows


def _hungry_in_hut(seed, place, hunger=0.7):
    w = World(random.Random(seed))
    w.place, w.hunger, w.apple_ready, w.windfall_timer = "hut", hunger, 999, 999
    w.drop_windfall(place)
    return w


@torch.no_grad()
def where_trial(g, ws, place, seed, with_sentence=True, random_acts=False):
    z = random.Random(seed)
    w = _hungry_in_hut(seed, place)
    h, last = torch.zeros(1, g.h), g.no_act(1)
    heard = ws.encode_ids(L.words(L.where_sentence(place)), 16) if with_sentence else []
    for _ in range(WHERE_STEPS):
        v, o, words, last, h = _creature_step(g, ws, w, heard, last, h, z, random_acts)
        _, ev = w.step(v, o, getattr(w, "next_mod", 0))
        if ev["verb"] == "take" and ev["obj"] == "apple" and ev["ok"]:
            return True
        b = L.describe(ev, w)
        heard = ws.encode_ids(L.words(b), 16) if b and z.random() < 0.6 else []
    return False


@torch.no_grad()
def asking_trial(g, ws, hunger, seed, random_acts=False, steps=10):
    z = random.Random(seed)
    w = _hungry_in_hut(seed, z.choice(WHERE_PLACES), hunger)
    le = L.Teacher(random.Random(seed), instructions=False)
    le.since_hint = -10 ** 6                       # no hints: it has to ask
    h, last, heard = torch.zeros(1, g.h), g.no_act(1), []
    for _ in range(steps):
        v, o, words, last, h = _creature_step(g, ws, w, heard, last, h, z, random_acts)
        _, ev = w.step(v, o, getattr(w, "next_mod", 0))
        if words:
            ev["words"] = words
            if "where" in words:
                return True
        sentence, _, _, _ = le.respond(w, ev)
        heard = ws.encode_ids(L.words(sentence), 16) if sentence else []
    return False


def phase5(g, ws, trials=30):
    rows = []
    for place in WHERE_PLACES:
        r = {"sentence": L.where_sentence(place)}
        for k, kw in (("with", {}), ("without", {"with_sentence": False}), ("random", {"random_acts": True})):
            r[k] = sum(where_trial(g, ws, place, 900 + s, **kw) for s in range(trials)) / trials
        r["verdict"] = verdict(r)
        rows.append(r)
    questions = {}
    for k, hunger in (("hungry", 0.7), ("full", 0.05)):
        questions[k] = sum(asking_trial(g, ws, hunger, 1300 + s) for s in range(trials)) / trials
    questions["random"] = sum(asking_trial(g, ws, 0.7, 1300 + s, random_acts=True) for s in range(trials)) / trials
    return {"where_q": rows, "questions": questions}


def verdict(r):
    """understood / not yet / not testable (does it anyway almost always)."""
    if r["without"] >= 0.7:
        return "not testable"
    return "understood" if r["with"] >= 0.7 and r["with"] - r["without"] >= 0.3 else "not yet"


def milestones(e):
    """Which phases are passed? (deliberately strict)"""
    p1 = e["phase1"]["hunger"] < 0.4 and e["phase1"]["hunger"] < e["phase1_random"]["hunger"] - 0.2
    trained = [verdict(r) for r in e["phase2"] if not r["never_trained"] and not r.get("utter")]
    utter = [verdict(r) for r in e["phase2"] if r.get("utter")]
    p4d = bool(utter) and sum(u == "understood" for u in utter) >= 0.7 * len(utter)
    testable = [u for u in trained if u != "not testable"]
    p2 = len(testable) >= 4 and sum(u == "understood" for u in testable) >= 0.7 * len(testable)
    p2n = any(verdict(r) == "understood" for r in e["phase2"] if r["never_trained"])
    p3 = e["phase3"]["correct"] >= 0.7
    b = e.get("phase4", {}).get("creature")
    p4 = bool(b) and b["hungry"]["apple"] >= 0.6 and b["hungry"]["apple"] - b["full"]["apple"] >= 0.3
    p4b = bool(b) and b["bast_missing"]["bast"] >= 0.5 and b["bast_missing"]["bast"] - b["all_there"]["bast"] >= 0.3
    p4c = bool(b) and b["requests"] >= 10 and b["first_person_share"] >= 0.5
    res = {"Phase 1 · Feeds itself": p1, "Phase 2 · Understands trained instructions": p2,
           "Phase 2b · Understands an instruction it was never trained on": p2n,
           "Phase 3 · Describes what just happened": p3}
    res.update({"Phase 4 · Asks for an apple when hungry": p4,
                "Phase 4b · Asks for what is missing to build": p4b,
                "Phase 4c · Asks in first person (“I want …”)": p4c,
                "Phase 4d · Repeats on request (“Say …!”)": p4d})
    p5 = e.get("phase5")
    if p5:
        with_s = sum(r["with"] for r in p5["where_q"]) / len(p5["where_q"])
        without = sum(r["without"] for r in p5["where_q"]) / len(p5["where_q"])
        f = p5["questions"]
        res["Phase 5 · Finds food when told where it is"] = with_s >= 0.7 and with_s - without >= 0.3
        res["Phase 5b · Asks where food is when hungry"] = f["hungry"] >= 0.5 and f["hungry"] - f["full"] >= 0.3
    p6 = e.get("phase6")
    if p6:
        le = p6.get("reading")
        res["Phase 6 · Reads: guesses the next word in stories"] = bool(le) and le["perplexity"] < le["unigram"] / 3
        res["Phase 6b · Understands words it only knows from books"] = any(
            r["verdict"] == "understood" for r in p6["synonyms"])
    p7 = e.get("phase7")
    if p7:
        res["Phase 7 · Answers questions about itself"] = sum(r["verdict"] == "understood" for r in p7["questions"]) >= 4
    p8 = e.get("phase8")
    if p8:
        res["Phase 8 · Tells its friend where food is"] = any(r["verdict"] == "understood" for r in p8["friend"])
    p11 = e.get("phase11")
    if p11:
        combos = [r for r in p11 if r["new"] and r["kind"] != "never heard"]
        fresh = [r for r in p11 if r["kind"] == "never heard"]
        res["Phase 11 · Understands a known frame with a new verb (“Can you go to the river?”)"] = \
            sum(r["verdict"] == "understood" for r in combos) >= len(combos) / 2
        res["Phase 11b · Understands a frame it never heard (“Could you take a stone?”)"] = \
            sum(r["verdict"] == "understood" for r in fresh) >= len(fresh) / 2
    p10 = e.get("phase10")
    if p10:
        trained = [r for r in p10["pairs"] if not r["held_out"]]
        fresh = [r for r in p10["pairs"] if r["held_out"]]
        res["Phase 10 · Understands big and small (“Take a small branch!”)"] = \
            sum(r["verdict"] == "understood" for r in trained) >= 2
        res["Phase 10b · Combines words it never heard together (“big stone”)"] = \
            any(r["verdict"] == "understood" for r in fresh)
        im = p10.get("imagined") or []
        res["Phase 10c · Imagines a big stone without ever hearing of one"] = bool(im) and all(
            r["verdict"] == "understood" for r in im if r["held_out"])
    p9 = e.get("phase9")
    if p9:
        res["Phase 9 · Imagines what it knows – and knows what it doesn’t"] = (
            sum(r["verdict"] == "understood" for r in p9["things"]) >= 3
            and (p9["uncertainty_unknown"] or 0) > 2 * p9["uncertainty_known"])
    return res


SITUATIONS = {"hungry": ({}, 0.7), "full": ({}, 0.05), "bast_missing": ({"branch": 1, "stone": 1}, 0.1),
         "all_there": ({"branch": 1, "stone": 1, "bast": 1}, 0.1)}
WITH_BUILD_TASK = {"bast_missing", "all_there"}          # "Build a stone axe!" – so it has a reason


@torch.no_grad()
def request_trial(g, ws, situation, seed, random_acts=False, steps=10):
    z = random.Random(seed)
    w = World(random.Random(seed))
    w.place = "workshop"
    things, hunger = SITUATIONS[situation]
    for d, n in things.items():
        w.backpack[d] = n
    w.shuffle_sizes()
    w.hunger = hunger
    le = L.Teacher(random.Random(seed), instructions=False)
    h, last, heard = torch.zeros(1, g.h), g.no_act(1), []
    if situation in WITH_BUILD_TASK:
        heard = ws.encode_ids(L.words(le.new_task(w, ("build", "stone_axe"))), 16)
    said = []
    for _ in range(steps):
        v, o, words, last, h = _creature_step(g, ws, w, heard, last, h, z, random_acts)
        _, ev = w.step(v, o, getattr(w, "next_mod", 0))
        if words:
            ev["words"] = words
            said.append(words)
        sentence, _, _, _ = le.respond(w, ev)
        heard = ws.encode_ids(L.words(sentence), 16) if sentence else []
    return said


def phase4(g, ws, trials=20):
    out = {}
    for random_acts in (False, True):
        r = {}
        requests = first_person = 0
        for situation in SITUATIONS:
            hits = {"apple": 0, "bast": 0}
            for s in range(trials):
                said = request_trial(g, ws, situation, 500 + s, random_acts)
                for d in hits:
                    hits[d] += any(L.thing_from(x) == d for x in said)
                for x in said:
                    if L.thing_from(x):
                        requests += 1
                        first_person += "i" in x and "want" in x
            r[situation] = {d: n / trials for d, n in hits.items()}
        r["first_person_share"] = first_person / requests if requests else 0.0
        r["requests"] = requests
        out["random" if random_acts else "creature"] = r
    return out
