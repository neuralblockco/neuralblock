# NeuralBlock knowledge corpus

Questions and answers about the NeuralBlock protocol, so that the model the chain trains can answer questions about
the chain itself.

- `qa/*.jsonl`: the source items, one per line: `id`, `topic`, several phrasings in `questions`, and one `answer`.
- `train.jsonl`, `quiz.jsonl`: generated from `qa/` by the project's data pipeline. About 10% of the question/answer
  pairs are held out as `quiz.jsonl`, the evaluation quiz; they are never trained on.

The lane-file builder turns every training pair into a ChatML conversation (loss on the answer only), repeats it up to
four times, and caps it at 0.5% of a lane file. Facts that change over time are stated as rules, not current values.

Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © The NeuralBlock contributors.
