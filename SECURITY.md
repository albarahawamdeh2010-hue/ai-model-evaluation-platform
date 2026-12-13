# Security policy

## Supported use

This project is designed as a local-first portfolio demonstration. It is not configured for public multi-user deployment.

## Credentials and sensitive data

- Never commit provider API keys, passwords, access tokens, or populated local secret files.
- Keep real credentials in a local `.env` file or enter them through the dashboard password field.
- Do not include credentials in datasets, prompts, screenshots, issue reports, or exported reports.
- Review `data/runs.json` before sharing it. It may contain prompts, expected answers, and model responses from local evaluation runs.

## Untrusted inputs

- Treat uploaded JSON/CSV datasets and model responses as untrusted input.
- The Python evaluation method uses AST parsing and symbol inspection only; it does not execute submitted code.
- Do not add code execution for untrusted model output without a separately designed and independently reviewed sandbox.

## Public deployment

Before exposing this application publicly, add authentication, authorization, managed secret storage, request limits, and an appropriate privacy policy. These controls are not currently implemented.

## Reporting a vulnerability

Do not publish secrets or exploit details in a public issue. Contact the repository owner privately through GitHub to report a suspected security issue.
