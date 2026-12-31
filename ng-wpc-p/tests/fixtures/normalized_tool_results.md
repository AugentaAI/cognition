# Synthetic tool results

The first claim relies on splitting `gitBranchName` into words. The second
relies on recognizing `exit_code` and `original_token_count` in nested JSON.
The tool call itself succeeded even though the command returned 1.
In both cases, adding the word “fetched” should fail the grounding check.
