"""Part 14: forward deployed engineering (lessons 75-86).

A forward deployed engineer (FDE) takes an AI platform into one customer's
business and makes it work there: their data, their systems, their rules,
their people. This package holds the tools for that job.

roi            the business case: cost per unit before/after, payback, break-even automation rate
profiling      profile and clean messy customer data (CSV): types, nulls, formats, duplicates
pii            find and pseudonymise personal data before it reaches a model, and restore it after
sql            read-only, allowlisted, time-limited SQL for agents; execution-match evals
extraction     field-level evals for document extraction, consensus confidence, review thresholds
integrations   signed webhooks, idempotency keys, OAuth token caching
preflight      checks to run inside a customer's environment before go-live
audit          tamper-evident (hash-chained) audit log of everything the agent did
pilot          pilot scorecards and weekly status reports from usage events; corrections -> eval data
case           a complete fictional customer engagement to practise on (Harbor Mutual)
"""
