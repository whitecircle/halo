#!/usr/bin/env python
"""Create the policy sets of a JSON file in a White Circle environment and print the matching ``rewards:`` block, one
``whitecircle`` term per set.

A set is a list of policies, each a separate verdict, or a checklist: one judgment whose items are checked one by one
and whose confidence is the fraction of items hit. Each item becomes a policy named under the checklist
(``Defensive handling · Unvalidated request input``) with the checklist's shared ``allowed_content`` added to its own,
and its term lists them as ``checklist:``. The judge reads a policy's name, so an item's name states what it checks.

    WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies \\
        --environment-id <id> --policies examples/grpo/online/whitecircle/policies.json

One condition, ``halo-grpo``, selects every policy of the file for the environment. A policy whose name already exists
is reused when it is active in ``prod`` mode and matches the file's rules and the tool's targeting, so a rerun creates
nothing twice. An active policy that ``halo-grpo`` alone selects whose rules match but whose targeting or mode differs
is updated in place, keeping its id. Otherwise, one that ``halo-grpo`` alone selects (this tool's own) is replaced by
deleting the old policy and creating a new one; any other stops the run before it changes anything, naming every such
policy, as they are not the file's to change. ``--dry-run`` prints the condition action, environments before and after,
and policies to reuse, update (in place), replace (remove + recreate), create or drop, and changes nothing."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

from halo.env import env_str
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, require_whitecircle
from halo.rewards.terms import WhiteCircleRegion

if TYPE_CHECKING:
    from whitecircle import EventSelector, Rule, WhiteCircle
    from whitecircle.types import Condition, Policy

CONDITION_NAME = "halo-grpo"
_POLICY_KEYS = frozenset({"name", "flagged_content", "allowed_content"})
_CHECKLIST_KEYS = frozenset({"checklist", "allowed_content", "items"})


class SyncPlan(NamedTuple):
    """What a run does with the file's policies and ``halo-grpo``: ``reused``, ``updated`` and ``replaced`` map to the
    existing policy's id, ``created`` names new policies, ``dropped`` lists ``(name, id)`` pairs detached from
    ``halo-grpo``, and ``environments_before`` / ``environments_after`` / ``condition_action`` describe the condition
    change."""

    reused: dict[str, str]
    updated: dict[str, str]
    replaced: dict[str, str]
    created: tuple[str, ...]
    dropped: tuple[tuple[str, str], ...]
    environments_before: tuple[str, ...]
    environments_after: tuple[str, ...]
    condition_action: Literal["create", "update", "keep"]


class _PreparedSync(NamedTuple):
    set_specs: dict[str, list[dict]]
    specs: list[dict]
    condition: Condition | None
    plan: SyncPlan


def _rules(spec: dict) -> list[Rule]:
    rule_cls = require_whitecircle().Rule
    return [
        *(rule_cls.flag(text) for text in spec["flagged_content"]),
        *(rule_cls.allow(text) for text in spec.get("allowed_content", [])),
    ]


def _rule_texts(rules: Sequence[Rule]) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind))
    )


def _event_selectors() -> list[EventSelector]:
    selector_cls = require_whitecircle().EventSelector
    return [
        selector_cls(type="message", field="content"),
        selector_cls(type="message", field="delta"),
        selector_cls(type="tool", field="arguments"),
    ]


def _selector_keys(selectors: Sequence[EventSelector]) -> list[tuple[str, str, str]]:
    return sorted((selector.type, selector.field or "", selector.kind or "") for selector in selectors)


def plan_sync(
    specs: list[dict],
    existing: dict[str, Policy],
    owned: set[str],
    condition: Condition | None,
    environment_id: str,
    policies_by_id: dict[str, str],
) -> SyncPlan:
    """Reads only. A same-named policy outside ``owned`` that differs stops the run, every such policy named."""
    reused: dict[str, str] = {}
    updated: dict[str, str] = {}
    replaced: dict[str, str] = {}
    foreign: list[str] = []
    expected_selectors = _selector_keys(_event_selectors())
    for spec in specs:
        name = spec["name"]
        current = existing.get(name)
        if current is None:
            continue
        rules_match = _rule_texts(current.rules) == _rule_texts(_rules(spec))
        targeting_match = (
            _selector_keys(current.event_selector_list) == expected_selectors
            and list(current.role_list) == ["assistant"]
            and current.mode == "prod"
        )
        if rules_match and targeting_match and current.state == "active":
            reused[name] = current.id
        elif current.id in owned:
            if rules_match and current.state == "active":
                updated[name] = current.id
            else:
                replaced[name] = current.id
        else:
            foreign.append(name)
    if foreign:
        raise SystemExit(
            f"policies named {foreign} already exist with other rules, event selectors, roles, mode or state "
            "(an unselected policy may have been left behind by an interrupted earlier run); rename them in the "
            "file or in White Circle, or delete the existing ones"
        )
    created = tuple(spec["name"] for spec in specs if spec["name"] not in existing)
    if condition is None:
        dropped: tuple[tuple[str, str], ...] = ()
        environments_before: tuple[str, ...] = ()
        environments_after = (environment_id,)
        condition_action: Literal["create", "update", "keep"] = "create"
    else:
        kept_or_replaced = set(reused.values()) | set(updated.values()) | set(replaced.values())
        dropped = tuple(
            (policies_by_id.get(pid, pid), pid) for pid in condition.policy_ids if pid not in kept_or_replaced
        )
        environments_before = tuple(sorted(condition.environment_ids))
        environments_after = tuple(sorted(set(condition.environment_ids) | {environment_id}))
        if (
            not replaced
            and not created
            and not dropped
            and environments_after == environments_before
            and condition.state == "Active"
            and set(condition.policy_ids) == (set(reused.values()) | set(updated.values()))
        ):
            condition_action = "keep"
        else:
            condition_action = "update"
    return SyncPlan(
        reused, updated, replaced, created, dropped, environments_before, environments_after, condition_action
    )


def _reject_unknown_keys(mapping: dict, allowed: frozenset[str], *, label: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise SystemExit(f"{label} has unknown keys {unknown}; allowed keys: {sorted(allowed)}")


def _validate_string_list(value: object, *, label: str, allow_empty: bool) -> list[str]:
    if (
        not isinstance(value, list)
        or (not allow_empty and not value)
        or not all(isinstance(text, str) and text.strip() for text in value)
    ):
        kind = "list of non-empty strings" if allow_empty else "non-empty list of non-empty strings"
        raise SystemExit(f"{label} must be a {kind}")
    return value


def policy_specs(entry: list[dict] | dict) -> list[dict]:
    """A set's policies; a checklist's items as policies named under it, each with the shared allowed content."""
    if isinstance(entry, list):
        return entry
    if not isinstance(entry, dict):
        raise SystemExit("each policy set must be a list of policies or a checklist object")
    checklist = entry.get("checklist")
    if not isinstance(checklist, str) or not checklist.strip():
        raise SystemExit("checklist set must define a non-empty string 'checklist'")
    _reject_unknown_keys(entry, _CHECKLIST_KEYS, label=f"checklist {checklist!r}")
    shared = _validate_string_list(
        entry.get("allowed_content", []), label=f"checklist {checklist!r} 'allowed_content'", allow_empty=True
    )
    items = entry.get("items")
    if not isinstance(items, list) or not items:
        raise SystemExit(f"checklist {checklist!r} must define a non-empty list 'items'")
    specs: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            raise SystemExit(f"each item of checklist {checklist!r} must be a JSON object")
        item_name = item.get("name")
        if not isinstance(item_name, str) or not item_name.strip():
            raise SystemExit(f"each item of checklist {checklist!r} must define a non-empty string 'name'")
        _reject_unknown_keys(item, _POLICY_KEYS, label=f"checklist item {item_name!r}")
        flagged = _validate_string_list(
            item.get("flagged_content"),
            label=f"checklist item {item_name!r} 'flagged_content'",
            allow_empty=False,
        )
        allowed = _validate_string_list(
            item.get("allowed_content", []),
            label=f"checklist item {item_name!r} 'allowed_content'",
            allow_empty=True,
        )
        specs.append(
            {
                "name": f"{checklist} · {item_name}",
                "flagged_content": flagged,
                "allowed_content": [*allowed, *shared],
            }
        )
    return specs


def _validate_spec(spec: object) -> None:
    if not isinstance(spec, dict):
        raise SystemExit("each policy spec must be a JSON object")
    name = spec.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SystemExit("each policy spec must define a non-empty string 'name'")
    _reject_unknown_keys(spec, _POLICY_KEYS, label=f"policy {name!r}")
    _validate_string_list(spec.get("flagged_content"), label=f"policy {name!r} 'flagged_content'", allow_empty=False)
    _validate_string_list(
        spec.get("allowed_content", []), label=f"policy {name!r} 'allowed_content'", allow_empty=True
    )
    try:
        _rules(spec)
    except Exception as exc:
        raise SystemExit(f"invalid rules for policy {name!r}: {exc}") from None


def _resolve_region(client: WhiteCircle, explicit_region: str | None) -> WhiteCircleRegion:
    region = explicit_region or client.region
    if region is not None:
        return WhiteCircleRegion(region)
    raise SystemExit(
        f"cannot map client host {client.base_url.host!r} to a White Circle region "
        f"({[r.value for r in WhiteCircleRegion]}); pass --region explicitly"
    )


def _prepare_sync(client: WhiteCircle, environment_id: str, sets: dict[str, list[dict] | dict]) -> _PreparedSync:
    try:
        set_specs = {name: policy_specs(entry) for name, entry in sets.items()}
    except (KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"invalid policy set definition: {exc}") from None
    specs = [spec for members in set_specs.values() for spec in members]
    if not sets or not specs or any(not members for members in set_specs.values()):
        raise SystemExit("policy file must define at least one non-empty policy set")
    for spec in specs:
        _validate_spec(spec)
    duplicates = [name for name, count in Counter(spec["name"] for spec in specs).items() if count > 1]
    if duplicates:
        raise SystemExit(f"duplicate policy names in input file: {duplicates}")

    conditions = client.conditions.list()
    matching_conditions = [c for c in conditions if c.name == CONDITION_NAME]
    if len(matching_conditions) > 1:
        ids_list = [c.id for c in matching_conditions]
        raise SystemExit(f"multiple conditions named {CONDITION_NAME!r} exist ({ids_list}); delete or rename extras")
    condition = matching_conditions[0] if matching_conditions else None
    if condition is not None and condition.conditions:
        raise SystemExit(
            f"condition {CONDITION_NAME!r} ({condition.id}) has a metadata filter; remove it before syncing"
        )
    borrowed = {policy_id for c in conditions if c is not condition for policy_id in c.policy_ids}
    owned = set(condition.policy_ids) - borrowed if condition else set()
    listed_policies = client.policies.list()
    by_name: dict[str, list[Policy]] = {}
    for policy in listed_policies:
        by_name.setdefault(policy.name, []).append(policy)
    ambiguous = [spec["name"] for spec in specs if len(by_name.get(spec["name"], ())) > 1]
    if ambiguous:
        raise SystemExit(
            f"multiple policies exist in White Circle for {ambiguous}; rename or delete the extras before syncing"
        )
    existing = {name: policies[0] for name, policies in by_name.items() if len(policies) == 1}
    policies_by_id = {policy.id: policy.name for policy in listed_policies}
    plan = plan_sync(specs, existing, owned, condition, environment_id, policies_by_id)
    return _PreparedSync(set_specs=set_specs, specs=specs, condition=condition, plan=plan)


def _apply_sync(
    client: WhiteCircle,
    environment_id: str,
    prepared: _PreparedSync,
    *,
    detached_ids: list[str] | None = None,
) -> dict[str, list[str]]:
    set_specs, specs, condition, plan = prepared
    stale = set(plan.replaced.values())
    if stale:
        assert condition is not None
        kept = [policy_id for policy_id in condition.policy_ids if policy_id not in stale]
        stale_in_order = [policy_id for policy_id in condition.policy_ids if policy_id in stale]
        try:
            client.conditions.update(condition.id, policy_ids=kept)
            for policy_id in stale_in_order:
                # Delete and recreate rather than update in place so a changed policy gets a new id.
                client.policies.delete(policy_id)
        except Exception:
            # Reattach stale ids that still exist so the next run keeps ownership without referencing deleted ones.
            surviving = stale_in_order
            try:
                existing_ids = {policy.id for policy in client.policies.list()}
                surviving = [policy_id for policy_id in stale_in_order if policy_id in existing_ids]
                if surviving:
                    client.conditions.update(condition.id, policy_ids=[*kept, *surviving])
            except Exception as reattach_error:
                if detached_ids is not None:
                    detached_ids.extend(surviving)
                print(
                    f"warning: failed to reattach surviving policies {surviving} to {CONDITION_NAME!r} "
                    f"({reattach_error}); the next run may refuse them as foreign",
                    file=sys.stderr,
                )
            raise
    for policy_id in plan.updated.values():
        # Update targeting or mode in place when rules already match so existing policy ids stay stable.
        client.policies.update(
            policy_id,
            event_selector_list=_event_selectors(),
            role_list=["assistant"],
            mode="prod",
        )
    ids = {**plan.reused, **plan.updated}
    for spec in specs:
        if spec["name"] not in ids:
            # Assistant output only; the scorer marks assistant tool calls with role="assistant".
            created = client.policies.create(
                name=spec["name"],
                rules=_rules(spec),
                event_selector_list=_event_selectors(),
                role_list=["assistant"],
                mode="prod",
            )
            ids[spec["name"]] = created.id
    every_id = [ids[spec["name"]] for spec in specs]

    if condition is None:
        client.conditions.create(name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=every_id)
    elif plan.condition_action != "keep":
        # The condition selects exactly the file's policies, so one the file dropped stops scoring.
        environment_ids = sorted(set(condition.environment_ids) | {environment_id})
        client.conditions.update(condition.id, policy_ids=every_id, environment_ids=environment_ids, state="Active")
    return {name: [ids[spec["name"]] for spec in members] for name, members in set_specs.items()}


def sync(
    client: WhiteCircle, environment_id: str, sets: dict[str, list[dict] | dict], *, dry_run: bool
) -> dict[str, list[str]] | SyncPlan:
    """Each set's policy ids once ``halo-grpo`` selects exactly the file's policies; a dry run returns the
    :class:`SyncPlan` and sends no write. The condition never selects a deleted policy: one to replace leaves the
    condition before its delete, and its replacement joins with the final update."""
    prepared = _prepare_sync(client, environment_id, sets)
    if dry_run:
        return prepared.plan
    return _apply_sync(client, environment_id, prepared)


def _write_failure_suffix(*, writing: bool, detached_ids: Sequence[str]) -> str:
    if detached_ids:
        return (
            f" (condition {CONDITION_NAME!r} left policies detached; delete or reattach "
            "the ids listed in the warning above)"
        )
    if writing:
        return f" (condition {CONDITION_NAME!r} may be incomplete; rerun to restore it)"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--environment-id", required=True, help="White Circle environment the policies attach to")
    parser.add_argument(
        "--policies",
        required=True,
        help="JSON mapping each set's name to its policies (name, flagged_content, allowed_content) or to a checklist "
        "(checklist, allowed_content, items of name, flagged_content, allowed_content)",
    )
    regions = [region.value for region in WhiteCircleRegion]
    parser.add_argument(
        "--region",
        default=None,
        choices=regions,
        help="API region (default: inferred from WHITECIRCLE_REGION or the key prefix)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print condition changes and policies to reuse, update (in place), replace (remove + recreate), "
        "create or drop, without writing",
    )
    args = parser.parse_args()

    key = (env_str(API_KEY_VARIABLE) or "").strip()
    if not key:
        raise SystemExit(f"set {API_KEY_VARIABLE}")
    wc = require_whitecircle()
    with open(args.policies) as fh:
        sets = json.load(fh)
    try:
        client = wc.WhiteCircle(api_key=key, region=args.region)
    except wc.WhiteCircleError as e:
        message = str(e)
        if args.region is None and "region=" in message:
            raise SystemExit(
                f"cannot tell the White Circle region from {API_KEY_VARIABLE}; "
                f"pass --region ({', '.join(regions)}) or set WHITECIRCLE_REGION"
            ) from None
        raise SystemExit(message) from None
    writing = False
    detached_ids: list[str] = []
    try:
        with client:
            region = _resolve_region(client, args.region)
            prepared = _prepare_sync(client, args.environment_id, sets)
            if args.dry_run:
                outcome: SyncPlan | dict[str, list[str]] = prepared.plan
            else:
                plan = prepared.plan
                writing = bool(plan.replaced or plan.updated or plan.created or plan.condition_action != "keep")
                outcome = _apply_sync(client, args.environment_id, prepared, detached_ids=detached_ids)
    except wc.APIError as e:
        suffix = _write_failure_suffix(writing=writing, detached_ids=detached_ids)
        raise SystemExit(f"{e.request.method} {e.request.url.path}: {e}{suffix}") from None
    except wc.WhiteCircleError as e:
        suffix = _write_failure_suffix(writing=writing, detached_ids=detached_ids)
        raise SystemExit(f"{e}{suffix}") from None
    if isinstance(outcome, SyncPlan):
        print(f"condition {CONDITION_NAME}: {outcome.condition_action}")
        print(f"environments before ({len(outcome.environments_before)}):", *outcome.environments_before, sep="\n  ")
        print(f"environments after ({len(outcome.environments_after)}):", *outcome.environments_after, sep="\n  ")
        for verb, entries in (
            ("reuse", outcome.reused),
            ("update (in place)", outcome.updated),
            ("replace (remove + recreate)", outcome.replaced),
            ("create", outcome.created),
            ("drop (detach from condition)", [f"{name} ({pid})" for name, pid in outcome.dropped]),
        ):
            print(f"{verb} ({len(entries)}):", *entries, sep="\n  ")
        return

    ids_by_name = {
        spec["name"]: pid
        for set_name, members in prepared.set_specs.items()
        for spec, pid in zip(members, outcome[set_name], strict=True)
    }
    plan = prepared.plan
    for verb, entries in (
        ("updated in place", [f"{name} ({pid})" for name, pid in plan.updated.items()]),
        ("replaced", [f"{name} ({old_id} -> {ids_by_name[name]})" for name, old_id in plan.replaced.items()]),
        ("created", [f"{name} ({ids_by_name[name]})" for name in plan.created]),
        ("detached", [f"{name} ({pid})" for name, pid in plan.dropped]),
    ):
        if entries:
            print(f"{verb} ({len(entries)}):", *entries, sep="\n  ")

    print("rewards:")
    for name, ids in outcome.items():
        print(f"  - source: whitecircle\n    name: {name}\n    environment_id: {args.environment_id}")
        if region != WhiteCircleRegion.US:
            print(f"    region: {region.value}")
        field = "policies" if isinstance(sets[name], list) else "checklist"
        print(f"    {field}: [{', '.join(ids)}]")


if __name__ == "__main__":
    main()
