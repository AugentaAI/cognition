"""Deterministic extractors, one module per rule type. Each returns candidate `Phrase`s with a
``priority``; `cognition.phrases.annotate.annotate_rule` resolves overlaps across all four.

Overlaps resolve LONGEST FIRST, and ``priority`` (lowest wins) only breaks a tie between spans of
equal length. Longest-first is what keeps a hash inside a path, a tracker key inside a branch name
or a date inside a date range from splitting the larger phrase. Priorities: 0 URLs, UUIDs and
backticked code; 1 tracker keys, GitHub references, branches, arXiv ids and hashes; 2 time
expressions; 3 paths, hosts and versions; 4 symbols, services, environments and namespaces;
5 quantities.
"""
