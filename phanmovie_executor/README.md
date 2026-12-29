# Executor prompt handling

The Executor sends the supplied text directly to the Gemma text encoder and
projection. Text encoder weights are still required. Legacy `enhance_prompt`
and `--enhance-prompt` options are accepted and ignored.

The Service rewrites V3 prompts by default. For isolated tests, set
`PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT=true` on the Service and restart
its preparation workers. See [prompt enhancement](../env.md#prompt-enhancement).
