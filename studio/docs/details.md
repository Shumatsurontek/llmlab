# Studio, in detail

Start with the [README](../README.md).

## The page

| Place | What it shows |
| --- | --- |
| Home | What needs you now, the latest version against the best prompt, and a box to ask Saphira |
| Saphira | The conversation with her. ⌘J opens it beside any other page |
| Data | The examples, by type, **Change the data** for the next run, and the frozen tests |
| Judge | For free answers only: your rules, and your check of the judge |
| Training | The runs. Each has five parts: examples, price, training, score, next version |
| Answers | Every answer of a version next to another, mistakes first |
| Benchmark | Every version against every way to prompt the original, then the versions between them |
| Models | The model files on this Mac, a chat next to the original, how each was trained, and what the training changed inside |
| Agents | Two to four of your models that talk together in one thread |

## Command line

The same steps without the page:

```sh
cd studio/server
.venv/bin/studio run --examples 200 --gpu mac
.venv/bin/studio status
.venv/bin/studio stop <id>
.venv/bin/studio continue <id>
```

A run started in one place can be followed, stopped and resumed in the other. A training in progress goes on when the
studio is closed. The studio doesn't restart with the Mac.

## Where things run

| Step | Where | Cost |
| --- | --- | --- |
| Write examples, find false answers, propose | Claude, through `claude -p` | Your plan, with a limit shown first |
| Find copies of the tests, make the model file, score, chat | This Mac | Free |
| Train | This Mac or Modal, as you choose | Free, or the price you approve |

### When a training ends

At first, a training is tested 8 times on examples kept aside. Everything below reads those checks only. The training job never
receives the tests, so it can't choose on them.

| Setting | What it does | At first |
| --- | --- | --- |
| Step kept | The step with the lowest error on unseen examples goes in the model file. The last step is the other choice | Lowest |
| Stop early | Ends after this many checks in a row without a lower error | 3 checks |
| Checks during training | How many times it is tested. More checks find the best step more closely, and take time | 8 |
| Time limit | Ends by itself in time to save its best step. On Modal it also lowers the most you can pay | The studio's own |

- **A stop loses little.** The training is saved at each check. **Resume** goes on from there, with the same curve, on this
  Mac or on another machine. It starts from zero if the examples, the model or a setting that changes the learning are not
  the same.
- A full fine-tuning isn't saved on the way: each save would take several times the size of the model. After a stop, it
  starts from zero, and the page says so before you stop.
- **Make a version** on a stopped training uses its best saved step as it is, and goes on to the model file and the scores.
  Nothing more is trained, so nothing more is paid. The time of such a training is not used to estimate the next ones.
- The saves are deleted when the training is finished.
- **Only failures count.** A step can fail 3 times. A stop, a pause to charge, a restart of this Mac or a closed studio is
  not a failure. A step can be resumed 20 times in all. After that, you can still make a version from the best saved step.
- The page replays each choice of "stop early" on the trainings that you have finished: how often it would have kept the same
  best step, and the share of the steps that it would have saved.

### The machine at Modal

**Automatic** is the usual choice of card. It takes the cheapest one that has the memory and the time, among those whose
speed real trainings gave: today, the L4. The price page names the card before you approve, and it can't change after that.
You can also pick one (L4, A10, L40S, A100, H100 or H200), the region, the processor cores and the memory. The usual ones are
any region, 4 cores and 16 GB. A card without enough memory for the method can't be chosen. A card that has trained nothing
yet says "Not tried yet" and shows only the most it can cost.

- **Time limit:** the studio sets its own, 90 minutes at most. For long texts you can ask for 2 or 3 hours, at Modal only. The
  most you can pay follows: on an L4, $2.26 for 90 minutes, $2.92 for 2 hours and $4.26 for 3 hours.
- A chosen region costs 15% more at Modal, and the price includes it.
- The processor and the memory have a hard limit, because Modal bills what a job uses above what it asked for.
- Modal can move any GPU job to another machine, and gives it its full time again. So the job counts its own time from its
  first start: on a new machine it goes on from its last check, with only the seconds that were left, and turns itself off
  after them. The most you can pay includes one such move. It is tested with a stand-in, and has not happened on a real run yet.

On this Mac, a job starts on mains from 25% of battery and stops at 15%, and you can resume it. A Mac at full load can use more than its
charger gives, so scoring pauses at 12% and continues by itself at 20%. Every finished answer is kept.

## Training methods

You choose a method when you prepare a run, and can still change it before you approve the price. All five run on this
Mac and on Modal, and all give one GGUF file.

| Method | What it does | Learning rate at first |
| --- | --- | --- |
| LoRA | Trains a small add-on (rank 16) and leaves the model as it is | 0.0002 |
| LoRA+ | LoRA whose second half learns 16 times faster | 0.0001 |
| DoRA | LoRA that also learns how strong each change is, in about twice the time | 0.0002 |
| QLoRA | LoRA on a model squeezed to 4 bits, for the least memory | 0.0002 |
| Full fine-tuning | Changes every weight. It needs the most memory and can forget other skills | 0.00002 |

Noise (NEFTune) and the seed are settings of any method, in **Settings, Learning**. Times and memory in the page come from your own
runs. Until there is one, the page says "about" and uses short tests.

**Measure the prompts first**, on the form of a new version, scores the original and its prompts before any training,
free, on this Mac. It reads up to 200 messages kept aside and never a test, so the test can still judge a version. It
says that training has room to help when the whole 95% range of the best prompt stays ten points or more below 100%, and
shows the best prompt, ready to copy. The best of several prompts looks a little better than it is on the messages that
chose it. The first time, it may have to download and convert the original.

To compare methods without teaching yourself the tests, score each version on the messages kept aside only
(`--without-tests`, or **Score it on** in **Settings, Benchmarks**). **Benchmark, Between versions** compares them, and one button
then shows the tests to the version you choose.

```sh
.venv/bin/studio run --examples 0 --method dora --without-tests
```

## How a model is judged

- The tests in the `tests/` folder of a use case are frozen. An example that repeats a test message, even in other words
  or in another language, is left out. The comparison runs on this Mac, and Claude never reads a test message.
- A second model guesses the meaning from the answer alone, without the message. An answer counts when it is only
  emoji and its meaning is right.
- The trained model is compared with the **best** way to use the original: prompt, forced emoji, examples and
  thinking. It is also compared with the best one that doesn't think, at a similar speed.
- Two set-ups are compared message by message. A gap is real when its 95% range excludes zero, otherwise the page
  says "could be chance". The size of gap that a test usually detects is only shown as help: it decides nothing.
- The more versions you compare, the more likely one wins by luck. The page says so from the second version.
- 200 general questions show whether the model lost other abilities. Both models first see the same 8 solved
  questions, so that neither loses points on the form of its answer. They say nothing about conversation or French.
- When the right answer is a number and the answer is one too, the two are compared exactly and the judge has no say.
  This holds for the tests and for the messages kept aside.
- In the factual topics of the messages kept aside (`exact` in `project.toml`), the wrong meanings come from the same
  topic, so that they are close.
- The reference answers that come with each test are judged too: they show the best score this judge can give.

- The best prompt shows at least one solved example of every label. A prompt that never shows some answers loses on them,
  and makes training look better than it is.
- A forced format starts where the model starts its own answer, after its thoughts. Until 27 December 2026 the studio
  forgot the blank line that Qwen3 writes there, and the prompt with thinking came out too low on both Qwen3 models. LFM3
  writes none, so its scores don't change. LFM2.5 never reasons, and has no line with thinking.

### The rule that changed on 26 December 2026

At first the judge also decided about numbers. It accepted some wrong ones, such as 9️⃣ for 99. Since rule 2, a number
must be exactly the right one. **We decided this after seeing the results**, so here is its effect on every set-up. No
message and no saved answer changed. Only the harder test moves: on the first test every score stays the same.

| Set-up, harder test | Rule 1 | Rule 2 |
| --- | --- | --- |
| Examples, forced emoji, thinking (the best prompt) | 79.7% | 79.7% |
| Version 1, trained on this Mac | 73.3% | 72.0% |
| Version 2, trained on this Mac | 73.3% | 71.7% |
| Version 3, trained on Modal | 72.7% | 71.3% |
| Examples, forced emoji | 60.0% | 60.0% |
| Forced emoji | 57.3% | 57.0% |
| Prompt only | 41.7% | 41.7% |
| Original, no prompt | 2.0% | 2.0% |
| Reference answers | 97.7% | 97.7% |

It changes one verdict against the best prompt: version 3 is now really behind it (8.3 points, range 0.3 to 16.2). The
gaps of versions 1 and 2 could still be chance. Later versions only know rule 2.

The rule only compares two numbers. When a set-up answers a number question with other emoji, such as 🍎🍎🍎 for 3, the
judge still decides, and it can be generous: it accepted 🔢 for 99 from the best prompt. If only a right number or a
right count scored, the best prompt would get 77.3%, and version 3 could be level with it by chance. So its verdict is
at the edge.

Rule 2 is frozen. `rule_version` in `project.toml` names it, a test fails if the scoring code changes without a new
version, and scores made with two rules are never compared. The studio keeps the scores of rule 1 in its database.

- When a use case has one right answer, as a tool call or a label, code compares the two and no model judges. For a
  tool call, the tool and every value must be right. The order of the arguments doesn't count.

## The judge of free answers

- The rules of a use case are in its folder, in `rules.json`, with the result of your check. Any change of a rule gives
  other scores, so two sets of rules never meet in one table.
- The judge answers one closed question per rule, with a letter. Asked for “yes” or “no”, it said no to almost
  everything in our trials.
- It sees the conversation, the right answer, the answer to read and the rule, all as data. It never sees which model wrote
  the answer.
- For a check, a model before its training answers 40 messages of your examples with the best prompt and 20 with no
  prompt. The judge also reads right answers, and answers to other messages. The studio draws 20 of them, one per message,
  and takes those a model wrote first. None comes from a test.
- An answer you can't tell leaves the count. Under 15, the check needs more of them.
- Rules can be used only if their own latest check passed, or if no check was ever refused in this use case. So a refusal
  also stops the rules in use when nobody checked them.
- A refusal is kept for good. The same rules in another order, or with other spacing, are the same rules, and starting over
  doesn't erase it. When rules in use are refused, a run can't be created, approved, resumed or scored, and its training is
  kept.
- **What it does badly:** on 30 made-up replies with four rules, it agreed with us on 22, and every mistake was too strict.
  A rule such as “it gives the next step” fails an answer that needs none. With the first rule alone it was right on 26
  made-up pairs of 26, which were easy ones.

## Money

- The studio never lets Modal jobs pass $15 in total, over all runs (`server/src/studio/limits.py`).
- Before a job starts, its worst case is reserved: 10 minutes to begin, the longest run and the shutdown, at the full
  price of the GPU, processor and memory. A job that could pass the limit is refused.
- One GPU job at a time, no automatic retry, and a time limit that Modal itself enforces. The exception is two or three
  versions that you compare side by side: the sum of their highest prices is approved once and set aside before the
  first is sent. Each has its own machine, guard and stop, so one that fails never touches the others.
- If the highest price rises after your approval and before anything is sent, nothing leaves and the page asks again. For
  versions side by side, the sum decides.
- Versions side by side are compared on the messages kept aside, never on the tests. When the gap could be
  chance, the studio keeps the cheapest, or the best score at the same price. Each method is trained once, so this
  compares versions, not methods.
- Before it sends anything, the studio asks Modal which apps named `llmlab-studio` or `llmlab-studio-…` have a machine or
  wait for one. If one isn't in its own ledger, or if Modal doesn't answer, nothing leaves. Copies of the studio take
  turns to look and send. A turn ends by itself after 2 minutes, so a copy that died blocks nobody.
- The studio only sends a small guard to Modal, for about $0.01 a run. The guard sends the training, once, and ends it
  at its last moment, even when this Mac is off. So no training is ever at Modal without its guard.
- If no card is free within 10 minutes, the run stops. A machine that crashes while starting can't be told apart from
  that wait, so it is stopped too. The studio counts that time as an estimate, because Modal doesn't bill a wait.
- If Modal refuses to stop a machine, the guard tries again for up to 6 hours, and the page says so. The highest price
  can't hold during that time.
- One rare case can pass the highest price: a machine that crashes again and again while starting, and a guard that Modal
  leaves without a machine. That is about $0.38 more on an L4 for a guard away for 40 minutes, and more if it is away for
  longer. Only a budget set at Modal is a hard limit.
- After a sleep, a restart or a lost connection, the studio looks for its job at Modal and asks for the result before it
  judges the time. Modal keeps a result for 7 days.
- The studio says that a machine is off only when Modal says so. Until then the full reservation stays counted, new GPU
  jobs at Modal are refused, and the studio asks again every minute.
- The guard has run once for real. What is not proven at Modal yet is listed in the [README](../README.md#what-it-costs).

The studio only counts its own jobs. Everything of the studio on Modal is named `llmlab-studio`.

## Claude

`claude -p` runs in an empty temporary folder, with no tools, settings, plugins or memory. It returns JSON that must
match a schema. To use another account, change the configuration folder in **Settings**. The account shown
there is read when the page opens and is not saved.

For its proposal, Claude gets the settings, the curves, the whole scores on the tests, and the messages kept aside from
training: their scores by type and failed answers. It never starts anything.

### Saphira

She answers on Home, on her own page and beside the others. For one question she can use 3 calls to Claude and look at
6 things in the studio, within a greatest cost shown before you send: $0.10 with Sonnet. Each answer lists what she
looked at, what left your Mac and what it cost. When Claude has used $10 on this Mac, questions stop and a new version
that needs Claude is refused before anything is spent. A run you already approved keeps its own limit.

- She can read the settings, the curves, and the messages kept aside from training: their scores by type and failed
  answers. Of a test she only gets whole scores and gaps, never a score by type or a message, because a frozen test
  must not choose settings or examples. The proposal at the end of a run follows the same rule. A question that
  repeats a test message is refused.
- A type of message is called weak only when its likely range ends below that of the others. With too few messages
  kept aside, she says that she can't name one.
- For a use case made from traces she gets its goal, scores and counts, by tool or label for the messages kept aside.
  No message and no answer. A tool or a label that the goal doesn't name is only given a number.
- The button comes from a closed list and only opens a page, filled in when it is a new version. The server refuses
  anything else, so an answer can't start, spend, approve or delete.
- When an answer names a version that surely lost general abilities, the studio adds the loss below it.
- She remembers the last 3 questions of a conversation. Conversations stay in the studio's database, on your Mac.

## Traces

| Format | What is read |
| --- | --- |
| Chat messages, JSONL | One conversation per line, in the OpenAI or Anthropic shape, tool calls included |
| LangSmith | Runs exported in JSONL or Parquet. The longest model call of a thread is kept |
| Table: CSV, or flat rows in JSONL or Parquet | One question and its answer per row, found by the names of the columns. Rows with the same `conversation_id` are put back together |
| Claude Code, Codex | A session file, as the session ended. Subagents and abandoned branches are left out |

An unknown format is refused. A file that was cut asks before its whole lines are used. The page counts everything
that is left out, and why.

- **Limits:** 10 files, 100 MB per file, 5,000 conversations per import. An example, with what was said before it, must
  fit in 1,023 tokens. When one passes 255, the whole use case trains in smaller groups, with the same settings.
- **Private details:** patterns find emails, phone and card numbers, bank accounts, addresses, order numbers, keys and
  passwords. The language model that comes with macOS, and the words around them, find names. Each is replaced by an
  invented one, the same all through a conversation. The page shows the invented one. A detail in an unusual form, a
  nickname, a name in lower case or a name that stands alone can stay: mask it by hand.
- **Taken for a person by mistake:** a film or a city can be masked as a name, and the model would learn from the invented
  one. In Private details, press a name to see the real one and up to three places where it would show again. Then say
  that it isn't a person, or keep it masked. The names that come back in many conversations can be read one after the
  other. A word stays masked where someone is called so, or where it is part of a longer name that is still masked.
- **The only real detail that the page receives** is that one name, after your click. It goes to this page on this Mac. It is
  not logged, not saved, never sent to Saphira or Claude, and gone when the page closes. `tests/test_shown.py` holds one
  test for each of these limits. A word you show again is no longer private: the model can learn it and repeat it.
- **Its name:** suggested by code from words that several tools share, else from the name of the file. You can change it
  until the use case is made.
- **The split is by conversation,** and by person when the file says who wrote. The newest conversations are the test, or
  a fixed draw when some have no date. A conversation that asks almost the same as the test is left out.
- **An answer can follow a person or the result of a tool.** The test takes one answer from each of its conversations,
  drawn once.
- **The test's answers come from the traces.** Nobody checked them one by one, so some can be wrong.
- The conversations are in `traces/` and the use case in `projects/`, both in `~/.llmlab-studio`, outside the repository.
  Deleting an import deletes its conversations, and keeps the use case.

## A use case from a sentence

- **Bounds:** 20 drafts, 1,000 examples and 300 test messages in each, 50 messages for one call to Claude.
- **What Claude receives:** your sentence, then the goal, the rules, the labels and the six messages. To write examples it
  also gets the examples already written, to avoid repeating them, and never a test message.
- **Left out:** a message that says almost the same as another one, or as a message of the test.
- **Test:** its situations differ from those of the examples. The use case can't be created before the test is read.
- **Stop:** ends the writing between two calls. What is written stays, and what Claude used is counted.

## Changing the examples

`changes/ops.py` holds the four steps, with at most four in one change. Claude (`changes/voice.py`) only chooses among them:
its answer passes a schema, then the page shows what the steps would do to the real examples. `changes/desk.py` applies them
only if the examples are still the ones that were shown.

- Claude receives the sentence, the goal, the number of examples of each type and 8 examples of 300 characters at most. For a
  use case made from your traces, it receives the sentence and the number of examples, nothing else.
- A changed example loses its approval and passes the checks again. Undo puts back what the change touched, except the
  examples that you edited since.

## Public datasets

- **Read from:** the public search of huggingface.co, and the Parquet copy that datasets-server.huggingface.co keeps.
- **Bounds:** 4,000 rows to learn from, 400 read for the test, 250 MB and 180 seconds for a sample. Over one of them, the
  import stops and says so. A large dataset is read by pieces, from at most 4 of its files.
- **Same rows twice:** the draw is fixed by the name of the dataset, and the revision is kept with the use case.
- **Test:** the first part named test, validation or dev whose answers are not hidden. Without one, rows are drawn and set
  aside. Near copies of a test message, and of the general questions, are left out of the training.
- **Columns:** guessed from their names, and you can change each one. Several choices become letters.
- **Masked:** secrets and email addresses. Names in public data stay as they are.
- **Labels:** a label with fewer than 5 test messages counts in the score, and shares a line in its details.
- **Numbers:** right as agreed, and right in any form, are two scores.

## Benchmarks outside the use case

- **What they are:** 200 public questions each: broad knowledge, reading in French, arithmetic and following instructions.
  You choose them before a run or after its scores. They never choose a setting or an example.
- **Compared with** the original model, on the same questions, with no instruction. The more benchmarks a version takes, the
  clearer a gap must be to count.
- **Time** for LFM3 or Qwen3 1.7B on an M-series Mac: 5 to 9 s for each of the first two, 40 to 90 s for the other two.
- **A fall is a loss,** and the sentence at the top names it. One exception: on the two that need a written answer, a fall
  is *expected* when at least half of the version's answers have the form of its use case, such as only emoji. The page
  counts them, because a model that learnt emoji can still answer these questions in words, and get more of them wrong.

## A game with tools

`projects/crafting/` is an example to look at, not a use case to train. A model must make an item from others, with three
tools, and find the recipes by itself.

- **What it shows:** what training adds on one game. It doesn't rank untrained models, and the trained model isn't a better
  agent in general. It learned by copying a perfect player, on 3,000 games made by code with other names.
- **The result:** 65 of 73 games won, against 4 with the best prompt of the same model, Qwen3 1.7B. One training, one seed.
  The 73 games never choose a setting.
- **Where the numbers come from:** the calls of both models are saved in `games/`. The server plays them again with the rules
  of the game each time, and counts.
- **The version** was trained outside the studio, with the same method. Its file isn't in this repository. If you have it, put
  it in `outside/crafting/model.gguf`: the page then offers to add it, checks it is the right one, and copies 1.8 GB.
- **What is missing:** the studio teaches one answer per example, and a game has up to 28 calls to learn.

## Inside the model

- **Start:** only your click. It runs on this Mac in the studio's queue, after every run, and it is free. It takes about
  75 s and 11 GB for LFM3 1.7B, 60 s and 7 GB for Qwen3 0.6B. The studio checks the free memory first.
- **What it does:** it loads the original and the trained model in 16 bits, swaps blocks between them, and asks for every
  message kept aside at each place of the line, with no randomness. A stop keeps the points already measured.
- **What it counts:** only what code can check. For emoji: a right number in any form, a right number in emoji, ✅ or ❌
  given, ✅ or ❌ right, only emoji. For tool calls: the right tool named, the right tool in a valid call, a whole right
  call. For labels: the right label in any form, and as agreed. Free text needs a reader, so it can't be measured.
- **The sentence at the top** says that a score moved only when the 95% range of the gap (Newcombe) excludes zero.
  Along the line, where every place is looked at, a mix is called worse only when the two ranges don't meet.
- **What it needs:** the trained weights. An add-on, such as LoRA, is always kept, because it takes about 60 MB. A full
  fine-tuning keeps its weights only if you ask, in **Settings, Saved steps** or with `--keep-weights`: 1.5 GB more for Qwen3 0.6B,
  3.5 GB for LFM3 1.7B. Deleting the model file deletes them too.
- **What it can't say:** which blocks to train, or where a skill is. A mix can fail only because its parts were never
  trained together.

### Activations

- **What it shows:** what goes through each block, token by token, for one message: the message, then the answer of the
  version. The difference comes first, with a random change of the same size beside it, then before and after. Beside
  the grid, the loop: each model writes its own answer, and the same blocks run again for each token.
- **Start:** only your click, on 5 messages kept aside, or on one you write. It goes before the points of the line and
  after every run. Measured on an M-series Mac: 12 s and 11 GB for LFM3 1.7B, 6 s and 5 GB for Qwen3 0.6B. Most of it is
  loading the models and the random change, so one message takes almost as long as five.
- **Difference:** both models read the same text. For each block and token, the size of the gap between the two
  activations, divided by the size of the original's. The scale is fixed: 0 to 100% or more.
- **Random change:** every weight that the training touched moves by the same amount, in random directions. Mean of 3
  draws.
- **Before and after:** how far a block moves what it is given, divided by the size of what it is given. The two look
  alike, because training changes that little.
- **The headline** says that the change peaks just before the answer only when that token is at least 10% above every
  other one, instruction left out. For version 3 of LFM3 that holds on 93 of 96 messages kept aside. In 76 of 96, one
  word of the instruction differs more.
- **What it can't say:** that a block matters. A big difference is not proof, and the line in Blocks tests that.
- **What leaves this Mac:** nothing, until you ask Saphira. She then gets averages. From this page, she also gets both
  answers to the message shown, never the message. For a use case made from traces, or a message you wrote, only
  averages.
- **Files:** `activations/` in the folder of the version, one file per message. The last 10 written messages are kept.

## Agents that talk together

Every version on this Mac and every original is an agent with a name and an animal, which you can change. An original
has a character. A trained version has none until you write one, since its training already decides how it speaks. The
lists show the originals and the newest version of each use case, with the older ones folded. How it speaks comes from
its training: words, only emoji, a tool call or a label. The animal is its family. The color is its own, given once. Two
of a group never wear the same one, nor two that are hard to tell apart for somebody who confuses red and green: one of
them then changes for that conversation.

- **What each agent reads.** One that has words reads who it is, who else is there with their characters, the subject, and
  up to 10 of the last messages, with names. A tool call is told to them as something the agent wants to do, because nothing is ever
  run. A specialist reads one message, the latest in words, with the prompt of its training.
  So nobody remembers more than the subject and 10 messages.
- **Who speaks next.** Whoever has been silent for long, then whoever was just named, then a draw with better odds for
  whoever waited longest. Never the same agent twice in a row.
- **What the studio steers.** Small models agree politely until something makes them move. So code gives each speaker with
  words one instruction before its message: disagree, give a detail, ask someone, tease, change the topic, or come back to
  the subject. A disagreement is often one that was asked for. The dots beside a name show the instruction, why this agent
  spoke, and the tries that were refused.
- **What is refused.** A message that repeats, that is empty, that isn't in the form of its training, that speaks as an AI
  or that says the instruction aloud. It gets 4 tries, then someone else speaks. A message that goes in circles is cut,
  shown as cut, and the others never read the loop.
- **"To Olive".** Shown only when it is sure: the message names her, or she named the one who speaks, or it is the one
  message that a specialist read.
- **The pace.** A message is written in about a second and checked, then its words are shown at reading speed.
- **Tool calls** are shown and never run.
- **Limits.** 4 agents, 50 messages or 30 minutes at a time, and up to 2,000 messages in all.
  After about 50 messages, small models often go in circles and believe facts they invented. So they stop there, and
  you can let them go on. Their models stay open together, so a group
  that needs more memory than this Mac has free is refused before it starts, with both figures. 4 GB are always left to
  your other apps. A conversation gives way to a training, and one runs at a time.
- **Closing.** The conversation is a process of its own and goes on without the page and without the studio. It closes its
  models itself. If it was killed, the next start of the studio closes them, and only those.
- **Kept.** Every message, on this Mac. Nothing is sent to Claude. The swarms from before are listed with the conversations
  and can be read, not continued.

## Add a use case

A use case is a folder in `projects/`.

| File | Role |
| --- | --- |
| `project.toml` | Goal, form of the answers, writing instructions, topics, baselines, tests, judge if any, names of the scores, version of the scoring rule |
| `tests/*.jsonl` | Frozen tests: message, right answer or right meaning, kind of message |
| `*.gbnf` | The grammar that forces the form, for the baselines |
| `examples.jsonl` | Optional: examples that come with the use case |

The form is one of five, in `server/src/studio/forms/`: `emoji`, `tool_call`, `tool_calls`, `number`, or `text`, with a list of labels
or free. It checks one example, compares two answers, says why one is wrong, and names what can be counted inside the
model. `privacy.stays_here` keeps a use case on this Mac.

## Change the look

Colours, type, spacing and motion are in `web/theme/tokens.css`, and the look of each part in `web/theme/studio.css`.
`web/theme/additions.css` holds the few rules that the design files don't cover. Pages only use the parts of
`web/components/` and hold no style.

The painting is drawn by `web/lib/paint.ts` from the curves of a real training, with the colours of
`web/theme/palettes.ts`. Without a version there is no painting. Set `--painting` to 0 in `tokens.css` to remove it.

## Known limits

- If you delete the folder of one of your use cases by hand (in `~/.llmlab-studio/projects/`) while its run or its measure
  waits, the studio stops working and says "There is no project named": put the folder back, then run `make stop` and
  `make start`, and the work goes on.
