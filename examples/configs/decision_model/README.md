# Decision Model Example

This example screens user input and assistant output with a decision model: a System One service, such as Jev from [TypeSafe AI](https://typesafe.ai), that answers each rule's yes/no question with a probability.

To test this configuration, set `OPENAI_API_KEY` and `TYPESAFE_API_KEY`, then run the CLI chat from the `examples/configs/decision_model` directory:

```bash
nemoguardrails chat
```

The structure of the config folder is the following:

- `config.yml` - The main model, the decider model, the decision model rules, and one input or output flow per rule.

For the request contract, configuration options, and privacy considerations, refer to the [Decision Model Integration](../../../docs/configure-rails/guardrail-catalog/community/decision-model.mdx) guide.
