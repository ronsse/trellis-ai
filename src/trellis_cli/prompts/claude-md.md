## Trellis memory

Trellis memory tools are connected. Use them as a loop, not a lookup.

Trellis domain for this repository: `<repo-name>`. Put it in context.domain
in every trace. A domain names the project or system the work belongs to (a
repository, service, dataset or product), never a kind of work. Leave
domain= off get_context unless you want only this project's items: it drops
items tagged with another domain.

- Before non-trivial work, call get_context(intent=<what you are about to
  do and why>, session_id=<a stable id for this session>). Keep the pack_id
  from the pack header and the item ids in backticks. "No context found" is
  a real answer: proceed.
- After meaningful work, call save_experience with a trace. A step's
  `result` is a JSON object, never a bare string; a failure goes in the
  step's `error` as a string.
- Grade the pack: record_feedback(pack_id=..., rating=0.0-1.0,
  helpful_item_ids=[...], unhelpful_item_ids=[...]). Feedback that names no
  item ids does not reach the learning loop. Skip it only if no pack_id was
  shown. If a served item is wrong, propose_correction(item_id=...,
  corrected_content=..., reason=...).
- To look up a graph entity by name, call find_entity(query=...).
- This applies to every dispatched subagent. Retrieval and grading are part
  of the task, not extra scope.
