# Security Policy

## Scope

This repository is an educational project for training and evaluating an Agent
trajectory safety monitor. It uses mock tool traces and does not execute
commands from trajectories.

## Reporting a problem

Please do not publish credentials, private data, or exploitable instructions in
an issue. Report security concerns privately to the repository maintainer.

## Credential handling

- Never commit API keys, tokens, cookies, private keys, or production logs.
- Configure the optional Judge client with environment variables.
- Rotate any credential that may have been exposed.
