# Loading

The process of store the input is opinionated and depend of the expected usage, we don't have a clear guidance
furthermore we will implement a first simple approach that will improve in future iterations.

## Key issues

### The Context Problem

There’s one significant issue: keeping context. Imagine this scenario: We have text about Berlin and chunk it into different paragraphs, but lose context to the overall topic. When I say “it’s more than 3.85 million…” what is “it” referring to? We lose context in this chunk.

This can be solved in multiple ways, depending of the cost and situation, a first list of possible solutions are listed
[here](https://github.com/NirDiamant/RAG_Techniques) under Context Enrichment 📚

## Process

1. Transform the input in markdown
2. Transform the markdown into Document (internal format)
3. Chunk the text and embed

## Misc 
- Additionally in some cases store the raw data for future analysis, this is implemented in src/store module
