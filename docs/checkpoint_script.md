# Checkpoint presentation script (4 min)

Slides: `CS6501_AISYSTEMS_checkpoint_slides_cardei_six.pdf`. Michael: title, slides 2–3 (~2:15).
Valentin: slides 4–5 and the closing (~1:45). Timings assume a relaxed ~150 words per minute.
*Italics* = what to do, not what to say.

---

## Michael (~2:15)

### Slide 1, title (~10 s)

Hi everyone! I'm Michael, this is Valentin. Our project is about teaching a *really* small
language model to do one job well: picking the right tool.

### Slide 2, the question (~65 s)

Picture an AI assistant. You type: *"Find flights from Boston to Chicago tomorrow."*

The assistant doesn't answer that itself. It has tools, like search flights, book a flight,
cancel a flight. Its job is to pick the right one and fill in the details: from Boston, to
Chicago, tomorrow. That's a tool call. *(point at the output box)*

Right now, most systems send every one of these requests to a huge general-purpose model. It
works, but it's like hiring a senior engineer to sort your mail. Slow and expensive, for a
pretty narrow decision.

So our bet is: take a tiny model, Qwen 3.5 with 0.8 billion parameters, train it on just this
task, and it could be almost as accurate, while being much cheaper and faster.

Which brings us to our question *(point at the bottom)*: can a model under one billion
parameters compete with models ten times its size?

### Slide 3, how we test it (~60 s)

To answer that, we need a fair test. We use BFCL, the Berkeley Function Calling Leaderboard.
It's the standard benchmark for this, and we use two parts of it.

**Multiple**: 200 questions where the model sees a few similar functions and has to pick the
right one. *"What's the capital of Brazil?"* Largest city, capital, or population? Capital.

**Live Multiple**: about a thousand *real* requests from real users, with messy real-world
APIs, like this one changing a latte order to large, coconut milk, extra sweet.

And the scoring is strict: the official checker compares the function name *and* every
argument. Close doesn't count.

One important thing: we never train on BFCL. So where does our training data come from?
Valentin?

---

## Valentin (~1:45)

### Slide 4, the data (~50 s)

Thanks, Michael! So, we build our own data, in four steps. *(walk left to right)*

**One**: a big model, Qwen3 235B, invents realistic tools, in small families of related APIs.

**Two**: a local 9B model writes a user request for one of those tools, plus the right answer,
and we mix in look-alike tools to make it tricky.

**Three**, and this is the important one: a second model solves each request *blind*, without
seeing the answer. If it doesn't agree, the example is gone. That throws out a third or more of
everything.

**Four**: we remove anything that looks like BFCL, so we're not secretly training on the test.

End result: about 5,000 examples in v1, 7,600 more in v2. And the whole dataset cost us…
about three dollars.

### Slide 5, results (~45 s)

So, does it work? *(point at the first rows)*

The base 0.8B model scores 60%. After fine-tuning: 82%. That's plus 22 points. It now
matches the 2B model and it's only about five points behind the 9B, a model eleven times
bigger.

Now the right side, the cost. *(point at the green row)* We answer in a quarter of a second.
The 9B needs almost a second and a half. So, five times faster, with eight times less memory:
2 gigs instead of 19.

And v2 teaches the model two new skills: saying "no tool fits" and making several calls at
once. That costs about a point here, and we think it's worth it.

### Closing (~10 s)

Next, we're going after the biggest remaining mistake: getting argument values exactly right.

So, Michael's question: can a tiny specialist compete? Pretty much, yes. Thank you!

---

## Numbers behind the script (if someone asks)

- BFCL mean (Multiple + Live Multiple): base 0.8B 60.3, ours 82.3 (v1, 2 epochs), 2B 80.6,
  4B 86.2, 9B 87.1. Seed spread on ours is about ±1.4.
- Speed: 0.25 s vs 1.36 s per request (5.4×). Memory: 2.28 GB vs 19.02 GB peak (8.3×).
- The 9B has 9.4B parameters, 11× ours.
- Blind check kept 68% of v1 and 55% of v2 examples. Total API cost ≈ $3.30.
- v2 (v1 + v2 data): 80.8 on the main test, but "no relevant tool" goes from 1% to 85% and
  several-call questions from 49% to 80%.
