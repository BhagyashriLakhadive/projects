# Financial client onboarding and document management

## Business context

Client onboarding for a financial or accounting practice involves collecting required documents, tracking progress, handling corrections and ensuring staff can only access cases assigned to them. My involvement in the private client portal included workflow review, acceptance testing and coordination of improvements around document submission, staff scope and authentication-related behavior.

## Public architecture

```
Client draft → required-document checklist → submission
    → assigned reviewer → review → correction or approval → archive
                ↘ state changes and document actions → audit trail
```

The reference implementation separates the state machine and metadata store from the API. SQLite persists case state, required document types, document revision numbers and audit events. Example actors have fixed client/reviewer roles and reviewer assignments. Only an owner may modify a draft. Submission requires the full checklist; submitted materials cannot be changed until a reviewer requests correction. Withdrawn and approved cases can be archived.

## Artifacts

[Executed workflow notebook](walkthrough.ipynb) · [SQLite workflow module](workflow.py) · [FastAPI endpoints](app.py) · [Computed workflow checks](example_results.json)

The executed workflow demonstrates incomplete-submission prevention, draft replacement and removal, cross-client authorization, reviewer-scope enforcement, review and correction cycles, approval and archiving. Recorded audit events support traceability of actions.

Run the local example with `python demo.py` or `uvicorn app:app --reload` from the project directory. Requests use the fictional `X-Demo-Token` header; sample actors appear in the workflow module. Only fictional strings prefixed with `SAMPLE-` are accepted and converted to hashes as metadata. Static tokens illustrate access boundaries but are not authentication suitable for production. Private portal source code, client files, identities, credentials and deployment configuration remain excluded.
