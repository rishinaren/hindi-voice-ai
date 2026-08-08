# Recording your voice

Everything downstream is bounded by this recording. A cloning model reproduces
what it hears, including the room, the mic's frequency response, and any
processing the OS applied on the way in. None of that is removable afterwards —
it becomes part of "your voice" as far as the model is concerned.

So the capture matters more than the quantity.

---

## Do this first (2 minutes, saves you 20)

Record **30 seconds** of Block 1 with your real setup and check it before
recording anything else:

```bash
.venv/bin/python python/voice/capture_audit.py --file <your-clip>.wav --quick
```

`--quick` is pure signal processing — no model, no download, well under a
second. It reports sample rate, clipping, level, noise floor, a reverb estimate
and whether your source is secretly band-limited, and tells you outright whether
the setup is usable. If it isn't, you've lost 30 seconds instead of a session.

The full audit — the same checks plus speaker-embedding consistency across
blocks — runs on the GPU box, not here. See the end of this document.

---

## Setup

**Mic.** A wired USB mic, or your phone's Voice Memos held ~15 cm off-axis
(slightly to the side of your mouth, not straight into it — kills plosives).
**Not AirPods or any Bluetooth headset.** Bluetooth mic profiles are
band-limited and heavily compressed; the clone will sound like a phone call
permanently.

**Room.** The quietest room you have. Soft surfaces help — a room with rugs,
a bed, curtains beats a kitchen. Reverb is the one defect that cannot be
undone later. Closets genuinely work.

**Processing off.** This is the step people skip:

- macOS: System Settings → turn **Voice Isolation** off (Control Centre → Mic Mode → Standard)
- Whatever app you record in: no noise suppression, no EQ, no auto-gain, no
  normalisation, no "enhance"
- Don't record through Zoom, Meet, Discord, or anything with a call pipeline

**Format.** Mono WAV, 48 kHz, 16- or 24-bit. Voice Memos gives you m4a — that's
acceptable but WAV is better if your app offers it. No MP3.

**Level.** Peaks around −6 dBFS. If your app shows a meter, aim for it bouncing
in the upper third without ever touching the top. Clipping is unrecoverable.

**Consistency.** One session, one mic, one room, one distance. If you have to
split across days, keep everything identical and tell me where the seam is —
the model will otherwise learn the inconsistency as part of your voice.

---

## How to actually record it

**Don't record one file per sentence.** Record each block as one continuous
take. Leave roughly one second of silence between lines — I segment on the
silences. If you flub a line, pause, say it again, and keep going; I cut the
bad take.

**Read like you're talking, not like you're narrating.** This is the single
biggest quality lever and it is entirely under your control. The clone inherits
your reading register. If Block 1 sounds like an audiobook, the agent will sound
like an audiobook answering questions. Talk to an imaginary person across the
table.

Files go in `data/voice/raw/`:

```
data/voice/raw/setA_block1.wav
data/voice/raw/setA_block2.wav
...
data/voice/raw/setB_conversational.wav
data/voice/raw/setC_heldout.wav
```

---

# Set A — reference (~20 min)

Read all six blocks. This is what the clone is built from.

## Block 1 — everyday lines

Neutral conversational register. Most of the phonetic mass lives here.

1. I'll be there in about ten minutes.
2. That's not really what I meant.
3. Can you send me the file when you get a chance?
4. It took longer than I expected, but it works now.
5. I think the whole thing is on the second shelf.
6. She said she'd call back after lunch.
7. There's a coffee place around the corner that stays open late.
8. Honestly, I forgot it was even happening today.
9. The weather turned cold much faster this year.
10. I've been meaning to fix that for weeks.
11. We should probably leave before the traffic gets bad.
12. He didn't seem particularly bothered by it.
13. Just put it wherever there's space.
14. My phone died halfway through the conversation.
15. It's cheaper if you buy the whole set at once.
16. I read about that somewhere, but I can't remember where.
17. They rebuilt the entire kitchen over the summer.
18. Nothing about this schedule makes any sense.
19. The train was delayed again this morning.
20. I'd rather walk than wait another twenty minutes.
21. That colour looks much better in daylight.
22. We ran out of almost everything last week.
23. The instructions were surprisingly clear for once.
24. I keep losing track of which one is which.
25. It smells like someone's burning toast.
26. She's been working on that project since March.
27. There's a small crack along the bottom edge.
28. I'll grab something on the way home.
29. Most of them left before the ending.
30. The battery lasts about six hours with normal use.
31. I wasn't expecting the room to be that big.
32. Everything got moved into storage on Thursday.
33. He plays guitar better than he admits.
34. The soup needs a lot more salt.
35. I finally got around to cleaning the garage.
36. That's the third time this month.
37. We could take the long way if you're not in a rush.
38. The screen keeps flickering when I plug it in.
39. I don't think anyone actually read the terms.
40. It's warmer near the window.
41. She grew up about an hour outside the city.
42. The whole street floods whenever it rains hard.
43. I bought the wrong size and never returned it.
44. There's usually someone at the desk until six.
45. He mentioned something about moving next year.
46. The photos came out much darker than they looked.
47. I'd forgotten how loud that place gets.
48. We're going to need a bigger table.
49. It only works if you hold the button down.
50. The whole thing costs less than a decent dinner.
51. I've never been particularly good at directions.
52. They finished the road work ahead of schedule.
53. My hands are freezing.
54. That book has been sitting on my desk for months.
55. She left a note on the counter.
56. It's the last door on the left.
57. I think the milk has gone off.
58. We watched the entire thing in one sitting.
59. The lock sticks unless you lift the handle.
60. Everyone agreed it was the right call.

## Block 2 — questions

Rising intonation, wh-questions, tag questions. The agent will ask and echo
questions constantly, and models trained only on statements flatten them.

1. Are you coming?
2. What time does it start?
3. Did you hear back from them yet?
4. Where did you put the keys?
5. Is this the right one?
6. Why would anyone do that?
7. How long has it been like this?
8. Can we talk about it tomorrow instead?
9. Who told you that?
10. Do you actually want to go, or are you just being polite?
11. Which floor is it on?
12. Have you eaten?
13. Isn't it supposed to be closed today?
14. What happens if I press this?
15. You're not serious, are you?
16. Should I wait outside?
17. When did they finally fix it?
18. Does anyone know how this thing works?
19. Could you say that again, slower?
20. Are we still meeting at the usual place?
21. Whose bag is this?
22. How much did the whole thing end up costing?
23. Is there any way to undo it?
24. Didn't you already try that?
25. What do you think I should do?

## Block 3 — emphasis and dynamics

Read these with real feeling. Flat delivery here produces a clone that can
never sound anything but flat. Push further than feels natural.

1. That is exactly what I was worried about.
2. No — absolutely not.
3. Oh, that's brilliant.
4. Wait, say that again?
5. I have no idea. None.
6. You're kidding.
7. Finally!
8. Hmm. I'm not sure that's right.
9. It was incredible, genuinely.
10. Ugh, not this again.
11. Okay, okay, I hear you.
12. That's the whole point!
13. Honestly? I don't care either way.
14. Hold on, hold on.
15. Perfect. That's exactly it.
16. I mean... maybe. I'd have to think about it.
17. Seriously, don't.
18. Yes! That worked!
19. Well, that's disappointing.
20. Look, it's not that complicated.

## Block 4 — longer passages

Read straight through without pausing between sentences. This is where breath
groups and clause-chaining prosody come from — the thing that makes a clone
sound like a person continuing a thought rather than a machine concatenating
sentences.

**One.** The strangest part wasn't that the building was empty, it was how
recently it had been full. There were still coats on the hooks by the door,
half-finished cups of coffee on three of the desks, and a whiteboard covered in
handwriting that nobody had bothered to erase. Whoever left had clearly expected
to come back within the hour.

**Two.** I've never understood why anyone would choose to drive that route. It
adds at least forty minutes, the scenery is nothing special, and you spend the
entire second half stuck behind lorries that can't get up the hill. The only
argument in its favour is that the coffee at the halfway point is genuinely
excellent, which, I'll admit, is not nothing.

**Three.** The recipe claims it takes twenty minutes, which is technically true
if you ignore the preparation, the resting time, and the twelve minutes you'll
spend looking for the pan you're sure you owned last month. In practice, it's
closer to an hour, and by the time you sit down to eat you're no longer hungry
enough to appreciate it.

**Four.** What surprised me most was how quickly everyone adapted. Within about
a week, the new system had stopped feeling like an imposition and started
feeling like the way things had always worked, which is either a testament to
good design or evidence that people will get used to almost anything if you
give them long enough.

**Five.** He tells the story slightly differently every time, and I've stopped
pointing it out. In the earliest version there were two of them and it happened
in September. Now there are four, it's the middle of winter, and someone's
brother is involved. I assume by next year there'll be a helicopter.

**Six.** The thing nobody warns you about is the silence. Not the absence of
noise exactly, because there's always something — the fridge, the pipes, a car
somewhere outside — but the absence of anyone else deciding what happens next.
It takes a while to stop finding that uncomfortable and start finding it
useful.

## Block 5 — hard cases

Numbers, dates, acronyms, names, technical vocabulary. Voice agents hit these
constantly and cloning models degrade badly on them without exposure.

1. The meeting is on Tuesday, March the third, at half past nine.
2. It's four hundred and seventeen dollars, before tax.
3. My number ends in double-two, seven, nine.
4. The file is about 1.8 gigabytes.
5. Send it to r dot narendran at gmail dot com.
6. Version 2.4.1 fixed most of the crashes.
7. It's roughly a twenty-three percent improvement.
8. The flight lands at 6:45 in the morning.
9. We measured 540 gigabytes per second, which is 54 percent of peak.
10. NASA, the FBI, and the WHO all published guidance.
11. Her name is Siobhan — S, I, O, B, H, A, N.
12. The address is 1420 Northwest Twelfth Avenue.
13. It runs on CUDA, but there's an ONNX build too.
14. Between 1994 and 2008 the population nearly doubled.
15. That's about negative fifteen degrees Celsius.
16. The p95 latency was one thousand seven hundred and sixty milliseconds.
17. I'll be back on the twenty-second, or possibly the twenty-third.
18. It's an RTX 4090 with twenty-four gigs of VRAM.
19. Three quarters of a cup, plus a tablespoon.
20. Call me at extension four-oh-two.
21. The ISBN starts with 978.
22. Chapter 12, section 3, paragraph 2.
23. It scored 87 out of 100 on the second attempt.
24. The URL is github dot com slash rishinaren.
25. Approximately 1.6 kilometres, so just under a mile.

## Block 6 — phonetic gap-fillers

Deliberately awkward. These cover sounds and consonant clusters that rarely show
up in the natural sentences above but that the model still needs to have heard.

1. The sixth sick sheikh's sixth sheep is sick.
2. She threshed three thousand thistles through the thick of her thumb.
3. Rural jurors judged the truthful burglar's worth.
4. The strengths of the twelfths were length and breadth.
5. Vivid azure visions of pleasure and leisure.
6. Which witch watched which wristwatch?
7. Crisp crusts crackle and crunch.
8. He squeezed through the sprawling, splintered scaffolding.
9. The youthful youth used unusual music.
10. Bright lights blinked behind the black blinds.
11. Fresh French fried fly fritters.
12. A loyal royal oyster spoiled the boiling broth.
13. Thoughtful authors thought nothing of it.
14. Glimpsed glimpses of glinting glass.
15. The angular anchor clanged and clanked.
16. Shrewd shrimps shrank from the shrill shriek.
17. Wednesday's worsted waistcoat was worthless.
18. Exhausted, the executive exercised excessive scepticism.
19. Plumbers plumbed the plumb-line's depths.
20. Zebras seized the zealot's frozen scissors.

---

# Set B — conversational (~3 min)

**Do not script this.** Hit record and talk. Read speech and spontaneous speech
have measurably different prosody, and a clone trained only on read speech
sounds like it's reading even when the agent is improvising.

Talk for roughly thirty seconds on each of these, in whatever order:

- What you worked on this week, explained to a friend who doesn't know the field
- The most annoying thing about your current setup
- Describe your walk or commute to somewhere you go often
- Explain the Hindi voice project to someone non-technical
- Something you've changed your mind about recently
- Whatever you were thinking about before you hit record

Filler words, restarts, and "um" are **fine** and actually useful. Don't clean
it up.

---

# Set C — held-out (20 sentences)

**These never go into the model.** They're the evaluation set: real recordings
of you, with known text, that the clone has never been conditioned on. That
gives two numbers that would otherwise be unobtainable —

- **Speaker-similarity ceiling.** Cosine between two real recordings of you sets
  the upper bound. Without it, a raw similarity score against synthesized audio
  is uninterpretable.
- **Round-trip intelligibility.** Known text means ASR over the synthesized
  version can be scored as word error rate, catching a clone that nails your
  timbre and mumbles.

Record these in the same session and setup as Set A, as one take with pauses.

1. The package should arrive sometime before the weekend.
2. I couldn't find a single reference to it anywhere online.
3. Are you free to look at this on Thursday afternoon?
4. It cost about ninety pounds, which felt steep at the time.
5. Nobody mentioned the ceiling was going to leak.
6. That's genuinely the best explanation I've heard.
7. We drove past the turning twice before noticing it.
8. What's the point of a warranty you can't actually claim?
9. She's spent the last decade working on exactly this problem.
10. The whole system restarts if you unplug the wrong cable.
11. I'd rather do it properly than do it quickly.
12. There were eleven of us, and only six chairs.
13. Honestly, I'd completely forgotten I'd agreed to it.
14. The measurement was two hundred and eight milliseconds.
15. Do you know whether the office is open on Monday?
16. It sounded much worse than it turned out to be.
17. He rewrote the whole thing over a single weekend.
18. The paint still hasn't dried after three days.
19. Which of these do you actually use day to day?
20. I'll believe it when I see the numbers.

---

## When you're done

Drop the files in `data/voice/raw/` and say so. Audio is gitignored; nothing
you record gets committed.

The files then go up to the rented box, where
[`capture_audit.py`](../python/voice/capture_audit.py) runs as **phase 0 of the
campaign — before a single model is downloaded** — and exits non-zero on a hard
failure. An abort there costs a few minutes of rental. Discovering the same
problem after the bake-off costs the bake-off.

Two things it produces that matter later:

- **A pass/fail on the recording itself.** If the capture is bad, everything
  measured afterwards is measuring the capture, not the clone.
- **The same-speaker cosine ceiling** — mean pairwise similarity between two
  real recordings of you. Every synthesized-vs-real score gets read against
  this. For reference, running it over clips of a single *synthetic* voice
  gives 0.826, not 1.0: even an identical source doesn't score perfectly, which
  is exactly why a bare cosine proves nothing on its own.
