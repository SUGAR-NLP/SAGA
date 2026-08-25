# Prompt files

This directory contains the complete operational system and user prompts used by the corresponding experiment scripts:

- `caf_*`: Case Applicability Frame extraction
- `aaf_*`: Article Applicability Frame extraction
- `rewrite_*`: conversational query rewriting
- `summary_*`: conversational query summarization
- `hyde_*`: hypothetical-document generation

The text files preserve the prompts used at runtime, including field definitions and examples. Placeholders in braces are filled by the generation scripts. Hosted model outputs may vary across independent API calls even when the prompt and decoding settings are unchanged.
