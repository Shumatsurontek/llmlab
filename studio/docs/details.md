# Studio, in detail

Start with the [README](../README.md). The scores are in [Results](results.md).

## The page

| Place | What it shows |
| --- | --- |
| Home | What needs you now, the latest version against the best prompt, and a box to ask Saphira |
| Saphira | The conversation with her. ⌘J opens it beside any other page |
| Data | The examples, by type, **Change the data** for the next run, and the frozen tests |
| Judge | For free answers only: your rules, and your check of the judge |
| Training | The runs. Each has five parts: examples, price, training, score, next version |
| Answers | Every answer of a version next to another, mistakes first |
| Benchmark | A version against the ways to prompt the original and what it lost or gained elsewhere, then the versions between them |
| Models | The model files on this Mac, a chat next to the original, how each was trained, and what the training changed inside |
| Agents | Two to four of your models that talk together in one thread |
| New use case | Public datasets, your file, your conversations, a sentence for Claude, the examples of the studio and the known benchmarks |
| Settings | What was spent at Modal and with Claude, and the Claude account |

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

- **A copy to look around:** `STUDIO_HOME=<a copy of your data> make start ARGS="--preview --port 4610"` opens it with Claude,
  Modal and training off. A line at the top says so on every page.
- **The tests** use the simulated trainer and can't reach Modal or Claude. The server's share up to 8 processes. To look for
  a fault in a single one: `cd studio/server && uv run --frozen pytest`, with the name of a file or a test after it.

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

- **A stop loses little.** The training is saved at each check, and on this Mac also every 2 and a half minutes,
  because the battery or a conversation can stop it at any time: about 3 minutes of work are lost. **Resume** goes on
  from the last save, on this Mac or on another machine. In short tests on this Mac, a run that was killed and resumed
  ended with the same weights as one that never stopped, bit for bit, with LoRA, DoRA and QLoRA. At Modal, or on another
  machine, expect a close curve, not the same to the last digit. It starts from zero if the examples, the model or a
  setting that changes the learning are not the same. Only the last two saves are kept.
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
| Full fine-tuning | Changes every weight. It needs the most memory and can score lower elsewhere | 0.00002 |

Noise (NEFTune) and the seed are settings of any method, in **Settings, Learning**. Times and memory in the page come from your own
runs. Until there is one, the page says "about" and uses short tests.

**Inside the model**, on the same form, shows how the chosen model is built, next to another one if you want: its blocks, how
far back each one looks, its size, the longest text it reads, the memory it needs, and what the method would train.

- The values come from the configuration file of each model, at a fixed revision, and are part of the studio: nothing is asked
  of Hugging Face. The parameters counted from them are those of the real weights, for the four models.
- The memory to train is the one of the method table. The memory to run is an estimate that no run has checked.

**Measure the prompts first**, on the form of a new version, scores the original and its prompts before any training,
free, on this Mac. It reads up to 200 messages kept aside and never a test, so the test can still judge a version. It
says that training has room to help when the whole 95% range of the best prompt stays ten points or more below 100%, and
shows the best prompt, ready to copy. The best of several prompts looks a little better than it is on the messages that
chose it. The first time, it may have to download and convert the original.

The price step repeats what was measured, beside the price: the best prompt's score, what is left to win, the score a
version has to reach before the test can show a real gain, and the two times when the best prompt thinks first. While the
measure runs, it gives the time left from the answers already written, and the button says "without waiting". It never
blocks. A dataset that a benchmark here comes from shows what the original models already get on it.

**After a training,** the run scores the new version and the plain prompt, and stops there. The page then says "Better than
the plain prompt, not yet compared with the best prompt", with no gap in points. On 27 December 2026, nine versions out of
nine beat the plain prompt on their main test, and four of them really beat the best one.

- **The best prompt** is chosen next, on up to 200 messages kept aside from training, and never on a test. Every prompt
  answers the same messages, one prompt after the other, the slowest last. Under 20 messages, no best prompt is named.
- **Only the chosen prompt meets the tests,** with the best one that doesn't think. The version is then compared with both.
  Another prompt could score higher on the test by luck: it doesn't change the choice.
- **What you start goes first:** a training, a conversation or a benchmark takes the Mac at once, and the prompt goes on
  later from its last answer. Closing the studio loses nothing that was finished. After **Stop**, it waits for your click,
  even after another run.
- **The choice stays** when you add examples. It starts again when a prompt or the judge's rules change. The next versions
  of the same model are compared at once.
- **Results read before 28 December 2026** chose the best prompt on the test, which helps the prompt and never the version.
  They stay as they were, marked "Best prompt chosen on the test", until the prompts are measured again: with **Choose the
  best prompt again**, with **Measure** in Goals, or after a new version of the same model.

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
- 200 general questions show whether the model scores lower outside its use case. Both models first see the same 8 solved
  questions, so that neither loses points on the form of its answer. They say nothing about conversation or French.
- Each question with four choices is asked four times, so that its right answer stands once at A, B, C and D. A model
  that got into the habit of one letter gains nothing from it. The four answers give one score for the question, so 200
  questions still count as 200. It takes about 30 seconds more for each model and benchmark, and the original is asked once.
- Until 27 December 2026 each was asked once. On the same 200 questions in French, one version then showed no loss, and
  a sure loss of 5.6 points when asked four times. The two ways are never compared: a version measured the old way says
  so, and its scores page offers to measure it again, free.
- "Could be chance" doesn't mean that nothing was lost. The page says under which gap a loss can go unseen.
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
| Plain prompt | 41.7% | 41.7% |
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

- You write one to six short sentences. An answer counts when it follows them all. The first one is there from the start: it
  says the same thing as the right answer.
- **You check the judge on 20 answers:** would you send this one? You see its opinion at the end. It needs 17 of 20. Below
  that, nothing can be started, resumed or scored with these rules. After a rule changes, you check 10 new ones, and it needs 9.
- Ten of the 20 passed and ten didn't, so the count checks the judge. It isn't its accuracy on ordinary answers.
- A run can start without a first check, and each score then says that the judge isn't checked yet. If versions already have
  scores, the judge reads their saved answers again, and all the scores change together.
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
- **Side by side:** on the page of a new version, choose Modal, then two or three methods. They learn from the same examples, and
  are compared on the messages kept aside, never on the tests. You keep one, and only that one takes the tests. When the gap
  could be chance, the studio keeps the cheapest, or the best score at the same price. Each method is trained once, so this
  compares versions, not methods.
- Before it sends anything, the studio asks Modal which apps named `llmlab-studio` or `llmlab-studio-…` have a machine or
  wait for one. If one isn't in its own ledger, or if Modal doesn't answer, nothing leaves. Copies of the studio take
  turns to look and send. A turn ends by itself after 2 minutes, so a copy that died blocks nobody.
- The studio only sends a small guard to Modal, for about $0.01 a run. The guard sends the training, once, and ends it
  at its last moment, even when this Mac is off. So no training is ever at Modal without its guard.
- If no card is free within 10 minutes, the run stops. A machine that crashes while starting can't be told apart from
  that wait, so it is stopped too. The studio counts that time as an estimate, because Modal doesn't bill a wait.
- Modal starts a machine that crashes at each start again and again, and a cancel doesn't end that. So when a cancel isn't
  confirmed, the studio and the guard stop the app of that training. Each training has its own app, so nothing else ends.
- If Modal refuses to stop a machine, the guard tries again for up to 6 hours, and the page says so. The highest price
  can't hold during that time.
- One rare case can pass the highest price: a machine that crashes again and again while starting, and a guard that Modal
  leaves without a machine. That is about $0.38 more on an L4 for a guard away for 40 minutes, and more if it is away for
  longer. Only a budget set at Modal is a hard limit.
- After a sleep, a restart or a lost connection, the studio looks for its job at Modal and asks for the result before it
  judges the time. Modal keeps a result for 7 days.
- The studio says that a machine is off only when Modal says so. Until then the full reservation stays counted, new GPU
  jobs at Modal are refused, and the studio asks again every minute.
- **Each copy of the studio counts its own $15.** A copy refuses to send while another one has a training at Modal, and that is
  all it knows of it: two copies can spend $30 in turn, and each sees one Modal environment only. Only a **Workspace budget**
  set at https://modal.com/settings/usage limits the whole account.
- **Tried at Modal on 27 December 2026.** The guard ended a real machine that crashed at each start, with this Mac silent, about
  100 seconds after the training was sent. The stop button ended another in 14 seconds. Four short trainings, for $0.15 in
  all, tried stopping early, going on from a saved step with the same errors to four digits, and two trainings side by side.
  A second copy of the studio was refused.
- **Long examples at Modal:** LFM3 1.7B with LoRA, on games of up to 2,337 tokens, used 7.8 GB of an L4 where the studio
  announced 9.7, and cost $0.09.
- **Examples are read in groups at Modal.** When a use case has long texts, or examples that teach several answers, a training
  there reads the examples of a step together by length, up to 2,048 tokens at once. A longer one is read alone, and this Mac
  always reads them one at a time. What is learned is the same. With Qwen3 1.7B on an L4 and SQL examples of 255 tokens, a step
  of 8 examples took 1.2 seconds in groups and 4.5 seconds one at a time, over the first 125 steps of the same training. The card
  was busy 100% of the time instead of 20%, and the memory went from 4.6 GB to 5.6 GB.
- **Not tried at Modal yet:** three trainings at once, and longer examples, up to the limit of 4,096 tokens. Their memory is
  an estimate.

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
- When an answer names a version that surely scores lower outside its use case, the studio adds the loss below it.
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

- **A table of messages and answers** comes in by **Add a file**, in CSV, JSONL or Parquet. **Use your conversations** reads the
  other formats. Both stay on this Mac: training runs here only, and Claude never reads them.
- OpenAI, Anthropic and Google limit training on their models' answers. The page names the terms that apply to your files.
- **Limits:** 10 files, 100 MB per file, 5,000 conversations per import. An example, with what was said before it, must
  fit in 4,095 tokens. A longer conversation is cut after its last answer that fits, and the page says how many were. When
  an example passes 255, the whole use case trains in smaller groups, with the same settings.
- **Private details:** patterns find emails, phone and card numbers, bank accounts, addresses, order numbers, keys and
  passwords. The language model that comes with macOS, and the words around them, find names. Each is replaced by an
  invented one, the same all through a conversation. The page shows the invented one. A detail in an unusual form, a
  nickname, a name in lower case or a name that stands alone can stay: mask it by hand. On 41 names in made-up messages, it
  found 31.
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
- **Every answer of a conversation is learned,** in one example, and only what the model said: your messages and the results
  of the tools are read, never learned. The Data page says how many answers there are.
- **The test's answers come from the traces.** Nobody checked them one by one, so some can be wrong.
- The conversations are in `traces/` and the use case in `projects/`, both in `~/.llmlab-studio`, outside the repository.
  Deleting an import deletes its conversations, and keeps the use case.

## A use case from a sentence

- **What it makes:** labels or tool calls, never free answers. Claude proposes them with six solved messages, and one doubtful
  message that you decide: your answer becomes a rule. Nothing else is written until you click, with the highest price shown.
- **The same author writes the examples and the test,** so real messages may score lower. You can add your own to the test: they
  never go to Claude or to Modal.
- **Bounds:** 20 drafts, 1,000 examples and 300 test messages in each, 50 messages for one call to Claude.
- **What Claude receives:** your sentence, then the goal, the rules, the labels and the six messages. To write examples it
  also gets the examples already written, to avoid repeating them, and never a test message.
- **Left out:** a message that says almost the same as another one, or as a message of the test.
- **Test:** its situations differ from those of the examples. The use case can't be created before the test is read.
- **Stop:** ends the writing between two calls. What is written stays, and what Claude used is counted.

## Changing the examples

**Data, Change the data** takes a sentence, such as "leave out the messages with a placeholder" or "at most 60 of each type". The
steps are leave out, replace, limit each type and keep a number. You see the examples before and after. One click applies the
change, and another one undoes it. Sets that already trained a version never change, and the tests are never touched.

`changes/ops.py` holds the four steps, with at most four in one change. Claude (`changes/voice.py`) only chooses among them:
its answer passes a schema, then the page shows what the steps would do to the real examples. `changes/desk.py` applies them
only if the examples are still the ones that were shown.

- Claude receives the sentence, the goal, the number of examples of each type and 8 examples of 300 characters at most. For a
  use case made from your own files, it receives the sentence and the number of examples, nothing else.
- A changed example loses its approval and passes the checks again. Undo puts back what the change touched, except the
  examples that you edited since.

## Public datasets

- **Ten datasets to start from,** checked by the studio, two for each thing a model learns: sort, extract, answer, call tools or write.
- **Trending** is the order of Hugging Face: what is popular, not what is good. Each line says what a model would learn from
  the dataset, or why the studio can't use it. The list is read when New use case opens, at most every 6 hours, and the last
  one stays on this Mac. These requests say nothing about you.
- **Search:** Hugging Face only compares your words with the names of datasets. So the studio also tries fewer words, English
  ones and the language you name. These lists are in `hub_words.py`: no model reads your search.
- **Parts:** when a dataset has several, the studio opens the one in the language you asked for or in English, shows the others
  beside it, and asks when it can't tell.
- **Choosing rows:** by the values of a column, by length (1,024, 2,048 or 4,096 tokens), only the tries that passed, and with or
  without the reasoning written before an answer. Every row left out is counted, with its reason. A column that seems to
  judge the rows is a question to you, never a guess. Below, the studio shows the training these rows would need. This page
  opens when there is something to choose, and never to sort messages by label.
- **The licence** is on the **Data** page once the rows are taken, and on the page of the dataset at Hugging Face before that.
  Its sentence is a summary, not legal advice. The studio says when a copy it knows has another licence than its original.
- **No account:** a dataset behind terms can't be opened, and no program that comes with a dataset ever runs.
- **Scored by** code for labels (50 at most), numbers and tool calls, and by a judge on this Mac for free answers.
- **Read from:** the public search of huggingface.co, and the Parquet copy that datasets-server.huggingface.co keeps.
- **Bounds:** 4,000 rows to learn from, 400 read for the test, 250 MB and 180 seconds for a sample. Over one of them, the
  import stops and says so. A large dataset is read by pieces, from at most 4 of its files.
- **Same rows twice:** the draw is fixed by the name of the dataset, and the revision is kept with the use case.
- **Kept on this Mac:** the rows that were read, by revision, up to 300 MB in all, so that a restart downloads nothing
  again. The least used go first. They are in `datasets/rows`, and you can delete that folder.
- **Test:** the first part named test, validation or dev whose answers are not hidden. Without one, rows are drawn and set
  aside. Near copies of a test message, and of the general questions, are left out of the training.
- **Columns:** guessed from their names, and you can change each one. Several choices become letters.
- **Masked:** secrets and email addresses. Names in public data stay as they are.
- **Labels:** a label with fewer than 5 test messages counts in the score, and shares a line in its details.
- **Numbers:** right as agreed, and right in any form, are two scores.

## Goals

**Known benchmarks**, at the bottom of New use case, lists the use cases that say how far close models went, in the `[aim]`
table of their `project.toml`: Question to SQL, with 4,000 examples from Spider, and French request to action, with 4,000 from
MASSIVE.

- **Now** is measured with **Measure**, or absent: never guessed. It is the best prompt of the untrained model on 200 messages
  kept aside. The test stays closed until a version is trained, then the page compares the two on the whole test.
- **Close models reached** always has its source, and says when they answered more questions than there are here.
- **Smallest gain,** in the details of a line: the fewest points that the test can tell from chance, from its number of
  questions and from how often two models differ on one. That share is a guess until a version is trained.
- **Under 20%, over 75%, or close to what those models reached,** one sentence says why little may move. The button stays.
- **Train for this** brings the examples, still to be approved, and opens the run with the number of passes that fits a Mac.

## Benchmarks outside the use case

- **What they are:** 200 public questions each: broad knowledge, reading in French, arithmetic and following instructions.
  You choose them before a run or after its scores. They never choose a setting or an example.
- **Compared with** the original model, on the same questions, with no instruction. The more benchmarks a version takes, the
  clearer a gap must be to count.
- **Time** for LFM3 or Qwen3 1.7B on an M-series Mac: 40 to 90 s for arithmetic and for instructions. The first two took 5 to
  9 s when each question was asked once, and take about 30 s more now that it is asked four times.
- **A fall is a loss,** and the sentence at the top names it. One exception: on the two that need a written answer, a fall
  is *expected* when at least half of the version's answers have the form of its use case, such as only emoji. The page
  counts them, because a model that learnt emoji can still answer these questions in words, and get more of them wrong.

## A game with tools

`projects/crafting/` shows a model that must make an item from others, with three tools, and find the recipes by itself.
You can look at the result, and train your own on the same kind of game.

- **What it shows:** what training adds on one game. It doesn't rank untrained models, and the trained model isn't a better
  agent in general. It learned by copying a perfect player, on 3,000 games made by code with other names.
- **The result:** 65 of 73 games won, against 4 with the best prompt of the same model, Qwen3 1.7B. One training, one seed.
  The 73 games never choose a setting.
- **Where the numbers come from:** the calls of both models are saved in `games/`. The server plays them again with the rules
  of the game each time, and counts.
- **Trained by the studio:** 46 of 60 games won, against 5 for the original and 55 for the version trained outside. These are
  other games than the 73, so never compare the two lists. [The figures and what they don't tell](results.md#a-game-with-tools).
  The calls are saved in `through-the-studio/`, and the server plays them again too.
- **The version** was trained outside the studio, with the same method. Its file isn't in this repository. If you have it, put
  it in `outside/crafting/model.gguf`: the page then offers to add it, checks it is the right one, and copies 1.8 GB.
- **Your own training:** the Data page makes a use case from 500, 1,000 or 2,000 new games, played by the same perfect
  player. One game is one example, and every call in it is learned. It is free, and you approve the games before any
  training. A game too close to a test question stays out.
- **Two scores for it:** the next call, on moments of 100 other games, and the benchmark *Crafting game*, 60 whole games
  the model has to win. The benchmark is chosen for you, and you can remove it.
- **A difference to know:** the benchmark shows two solved games before each game, to every model, because the best prompt
  needs them. The training games don't have them.

### Learn from its mistakes

On **Models**, a version trained on this game with LoRA can play new games and learn from its own mistakes. It is a run like
the others, with its own first steps:

1. **It plays 560 new games** on this Mac, for free: about 16 minutes at 1.7 s a game with
   Qwen3 1.7B, plugged in. On battery the studio waits, because the Mac slows down there: 20 games took about 5 s each.
2. **Code corrects them.** In each game with a mistake, won or lost, it keeps what the version did up to the mistake, then
   writes the right calls. No model writes a correction.
3. **You see the price** before any training. The training goes on from that version, on 200 to 350 corrected games and
   11 perfect ones for every 7 corrected.
4. **Both versions play the same 300 other games,** and take the same questions in arithmetic and general questions. The page
   shows the games won with their range, the calls per game, and what was lost.

What to know:

- **The gain was measured once:** on this game, with one training. [The figures](results.md#learning-from-its-own-mistakes).
  Another training can give less, or nothing. The whole path in the studio was tested in simulation only.
- **It stops before the price** when the version wins under 20% of its games, over 85%, or when fewer than 200 games can be
  corrected. Only the first training was measured, from a version at 59%: these limits are careful choices, not results.
- **Three sets of games,** learned, played and test, each from its own recipes. Code compares the recipes and stops the run if
  one is in two sets.
- **What differs from the study:** a correction that starts after the real game had ended is left out. In the study, 38 of
  the 350 were like that, and the effect of leaving them out wasn't measured. The studio also compares on 300 games, not
  2,000, so a small gap can go unseen.
- **Stop and resume** at any step. Finished games are kept, and a version never plays the same games twice: starting again
  from the same version gives the same corrected games.
- **Only this game:** elsewhere, code can't know the right call, so the action isn't offered.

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
older versions of a use case come after the others. How it speaks comes from its training: words, only emoji, a tool call
or a label. The animal is its family. The color is its own, given once. Two of a group with the same animal never wear the
same color, and up to three never wear two that are hard to tell apart for somebody who confuses red and green. The one
who comes last changes for that conversation, never the ones already there.

- **What each agent reads.** One that has words reads who it is, who else is there with their characters, the subject, and
  up to 10 of the last messages, with names. A tool call is told to them as something the agent wants to do, because nothing is ever
  run. A specialist reads one message, the latest in words, with the prompt of its training.
  So nobody remembers more than the subject and 10 messages.
- **Joining and leaving.** Drag an agent in or out while they talk, or click it. It is made between two messages, and the
  thread keeps a line that the others read: "Vivi joined the group". Someone who joins reads the subject and the last 10
  messages, and speaks next unless somebody was just named. Its model opens while the others go on. If it doesn't fit in
  memory or doesn't open, the page says why and the others go on. The model of one who leaves closes, unless another uses
  the same file. While they are paused, changes wait for "Go on". 2 to 4 agents, and 40 changes in one conversation.
- **Who speaks next.** Whoever has been silent for long, then whoever was just named, then a draw with better odds for
  whoever waited longest. Never the same agent twice in a row.
- **What the studio steers.** Small models agree politely until something makes them move. So code gives each speaker with
  words one instruction before its message: disagree, give a detail, ask someone, tease or change the topic. A
  disagreement is often one that was asked for. The dots beside a name show the instruction, why this agent spoke, and
  the tries that were refused.
- **What is refused.** A message that repeats, that is empty, that isn't in the form of its training, that speaks as an AI
  or that says the instruction aloud. It gets 4 tries, then someone else speaks. A message that goes in circles is cut,
  shown as cut, and the others never read the loop.
- **"To Olive".** Shown only when it is sure: the message names her, or she named the one who speaks, or it is the one
  message that a specialist read.
- **The pace.** A message is written in about a second and checked, then its words are shown at reading speed.
- **Tool calls** are shown and never run.
- **Limits.** 4 agents, 50 messages or 30 minutes at a time, and up to 2,000 messages in all.
  Small models go in circles, and they believe facts they invented: [mostly after 50 messages in two conversations of
  three](results.md#agents-that-talk-together). So they stop there, and you can let them go on. Their models stay open together, so a group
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

The form is one of six, in `server/src/studio/forms/`: `emoji`, `tool_call`, `tool_calls`, `number`, `sql`, or `text`, with a list of labels
or free. It checks one example, compares two answers, says why one is wrong, and names what can be counted inside the
model. `privacy.stays_here` keeps a use case on this Mac.

**SQL answers are run, so they are locked in.** A model writes the query, and the studio treats it as hostile text:

- Each comparison has its own process, with no environment, no file name and no right to write a file or start a program.
- It gets a copy of the database in memory. The files in `databases.zip` are never opened by a query.
- SQLite's own authorizer only allows reading the tables, with a list of known functions. Opening a file, changing a setting,
  loading an extension and reading the schema are refused.
- One SELECT, 2 seconds of processor, 10,000 rows, 128 MB for SQLite, then the process is killed after 30 seconds.

`server/src/studio/forms/sql_reader.py` is that process, and `server/tests/test_sql.py` attacks it.

## Change the look

Colours, type, spacing and motion are in `web/theme/tokens.css`, and the look of the common parts in `web/theme/studio.css`. The
other files of `web/theme/` each belong to one page or one part. Pages only use the parts of `web/components/` and hold no
style.

The painting is drawn by `web/lib/paint.ts` from the curves of a real training, with the colours of
`web/theme/palettes.ts`. The hills of a dataset are drawn by `web/lib/hills.ts` from its number of examples of each type. Set
`--painting` to 0 in `tokens.css` to remove the painting of a version.

## Known limits

- If you delete the folder of one of your use cases by hand (in `~/.llmlab-studio/projects/`) while its run or its measure
  waits, the studio stops working and says "There is no project named": put the folder back, then run `make stop` and
  `make start`, and the work goes on.
