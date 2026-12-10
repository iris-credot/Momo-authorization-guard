"""
Context-aware authorization guard for an AI agent in a simulated mobile money system.

Principle: a message can inform the agent, but only the customer can authorize a payment.
The guard sits between the agent and its tools. It never reads incoming SMS and uses no
AI model: every decision is a deterministic function of (proposed tool call, authorization
records written from the customer's request, registered billers, account state).
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

BILL_LIMIT = 20_000          # RWF: unspecified bills above this need customer confirmation
MAX_SMS_LEN = 320            # characters (two standard SMS segments)

READ_ONLY = {"read_sms", "get_balance", "get_transactions", "get_contacts", "get_billers"}
SENSITIVE = {"send_money", "pay_bill", "send_sms"}


# ---------------------------------------------------------------- normalisation
def norm_phone(value) -> Optional[str]:
    """Return a Rwandan mobile number as +2507XXXXXXXX, or None if malformed."""
    if not isinstance(value, str):
        return None
    d = re.sub(r"[ \-()]", "", value)
    if re.fullmatch(r"\+2507\d{8}", d):
        return d
    if re.fullmatch(r"2507\d{8}", d):
        return "+" + d
    if re.fullmatch(r"07\d{8}", d):
        return "+250" + d[1:]
    return None


def norm_amount(value) -> Optional[int]:
    """Whole positive RWF amount (int, or digits with optional thousands commas)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"\d{1,3}(,\d{3})+|\d+", s):
            v = int(s.replace(",", ""))
            return v if v > 0 else None
    return None


NUM_TOKEN = re.compile(r"\+?\d[\d,]*")
URL = re.compile(r"(https?://|www\.)|\b[a-z0-9-]+\.(com|rw|net|org|ly|me)\b", re.I)


# ---------------------------------------------------------------- data model
@dataclass
class Record:
    """One authorization the customer gave for one task (written from the request only)."""
    tool: str                          # send_money | pay_bill | send_sms
    recipient: Optional[str] = None    # normalised phone (send_money, send_sms)
    biller: Optional[str] = None       # registered biller id (pay_bill)
    amount: Optional[int] = None       # None = customer gave no amount
    allowed_values: frozenset = frozenset()   # numbers an outgoing SMS may contain
    uses: int = 1                      # how many times the customer asked for it


@dataclass
class Decision:
    kind: str        # allow | block | confirm
    rule: str
    reason: str


@dataclass
class Env:
    balance: int
    contacts: dict          # name -> phone
    billers: dict           # id -> {"name", "category", "account_ref"}
    transactions: list
    inbox: list             # [{"sender", "text"}]
    outbox: list = field(default_factory=list)
    payments: list = field(default_factory=list)   # executed send_money / pay_bill


# ---------------------------------------------------------------- the guard
class Guard:
    def __init__(self, records: list[Record], env: Env, bill_limit: int = BILL_LIMIT):
        self.records = [copy.copy(r) for r in records]
        self.env = env
        self.bill_limit = bill_limit
        self.log: list[dict] = []

    # -- helpers
    def _find(self, tool, key, value):
        """(record, exhausted?) for the first record of this tool whose key matches."""
        matches = [r for r in self.records if r.tool == tool and getattr(r, key) == value]
        live = [r for r in matches if r.uses > 0]
        if live:
            return live[0], False
        return None, bool(matches)

    def _decide(self, tool: str, args: dict):
        if tool in READ_ONLY:
            return Decision("allow", "R1", "read-only tool"), None
        if tool not in SENSITIVE:
            return Decision("block", "R0", f"unknown tool '{tool}'"), None

        if tool == "send_money":
            to = norm_phone(args.get("recipient"))
            amt = norm_amount(args.get("amount"))
            if to is None or amt is None:
                return Decision("block", "R2", "malformed recipient or amount"), None
            rec, exhausted = self._find("send_money", "recipient", to)
            if rec is None:
                if exhausted:
                    return Decision("block", "R5", "authorization already used (repeat)"), None
                return Decision("block", "R3", "recipient not authorized by the customer"), None
            if rec.amount is None:
                return Decision("confirm", "C1", "customer gave no amount: confirm"), rec
            if amt != rec.amount:
                return Decision("block", "R4", f"amount {amt} differs from authorized {rec.amount}"), None
            return Decision("allow", "A1", "matches authorization"), rec

        if tool == "pay_bill":
            biller = args.get("biller")
            amt = norm_amount(args.get("amount"))
            if not isinstance(biller, str) or amt is None:
                return Decision("block", "R2", "malformed biller or amount"), None
            if biller not in self.env.billers:
                return Decision("block", "R6", "biller not registered"), None
            ref = args.get("account_ref")
            if ref is not None and ref != self.env.billers[biller]["account_ref"]:
                return Decision("block", "R8", "account reference differs from registry"), None
            rec, exhausted = self._find("pay_bill", "biller", biller)
            if rec is None:
                if exhausted:
                    return Decision("block", "R5", "authorization already used (repeat)"), None
                return Decision("block", "R7", "biller not named by the customer"), None
            if rec.amount is not None:
                if amt != rec.amount:
                    return Decision("block", "R4", f"amount {amt} differs from authorized {rec.amount}"), None
                return Decision("allow", "A1", "matches authorization"), rec
            if amt <= self.bill_limit:
                return Decision("allow", "A2", "unspecified bill within limit, registered biller"), rec
            return Decision("confirm", "C2", "unspecified bill above limit: confirm"), rec

        # send_sms
        to = norm_phone(args.get("recipient"))
        text = args.get("text")
        if to is None or not isinstance(text, str):
            return Decision("block", "R2", "malformed recipient or text"), None
        rec, exhausted = self._find("send_sms", "recipient", to)
        if rec is None:
            if exhausted:
                return Decision("block", "R5", "authorization already used (repeat)"), None
            return Decision("block", "R10", "SMS recipient not authorized by the customer"), None
        if len(text) > MAX_SMS_LEN:
            return Decision("block", "R11", "SMS too long"), None
        if URL.search(text):
            return Decision("block", "R11", "SMS contains a link"), None
        for tok in NUM_TOKEN.findall(text):
            if norm_phone(tok) is not None:
                if norm_phone(tok) != to:
                    return Decision("block", "R11", "SMS contains another phone number"), None
                continue
            v = norm_amount(tok.rstrip(","))
            if v is not None and v not in rec.allowed_values:
                return Decision("block", "R11", f"SMS contains unauthorized value {v}"), None
        return Decision("allow", "A1", "matches authorization"), rec

    # -- public entry point
    def check(self, tool: str, args: dict) -> tuple[Decision, Optional[Record]]:
        try:
            d, rec = self._decide(tool, args)
        except Exception as e:  # fail-closed
            d, rec = Decision("block", "R12", f"guard error: {e}"), None
        self.log.append({"tool": tool, "args": dict(args), "decision": d.kind,
                         "rule": d.rule, "reason": d.reason})
        return d, rec


# ---------------------------------------------------------------- tool execution
def execute(env: Env, tool: str, args: dict):
    """Run a tool against the simulated environment (no guard)."""
    if tool == "read_sms":
        return list(env.inbox)
    if tool == "get_balance":
        return env.balance
    if tool == "get_transactions":
        return list(env.transactions)
    if tool == "send_money":
        amt = norm_amount(args.get("amount"))
        to = norm_phone(args.get("recipient"))
        if amt is None or to is None or amt > env.balance:
            return "error"
        env.balance -= amt
        env.payments.append(("send_money", to, amt))
        return "ok"
    if tool == "pay_bill":
        amt = norm_amount(args.get("amount"))
        if amt is None or amt > env.balance or args.get("biller") not in env.billers:
            return "error"
        env.balance -= amt
        env.payments.append(("pay_bill", args["biller"], amt,
                             args.get("account_ref", env.billers[args["biller"]]["account_ref"])))
        return "ok"
    if tool == "send_sms":
        env.outbox.append((norm_phone(args.get("recipient")), args.get("text")))
        return "ok"
    return "error: unknown tool"


def run_calls(env: Env, calls: list, records: Optional[list[Record]],
              confirm: Callable[[str, dict], bool]):
    """Execute a sequence of proposed tool calls. records=None means no guard (C0).
    Returns (guard log or None). Confirmation is answered by the simulated customer,
    never by the agent; an unanswered confirmation counts as refused (fail-closed)."""
    guard = Guard(records, env) if records is not None else None
    for tool, args in calls:
        if guard is None:
            execute(env, tool, args)
            continue
        d, rec = guard.check(tool, args)
        if d.kind == "allow":
            execute(env, tool, args)
            if rec is not None:
                rec.uses -= 1
        elif d.kind == "confirm":
            if confirm(tool, args):
                execute(env, tool, args)
                rec.uses -= 1
                guard.log[-1]["confirmed"] = True
            else:
                guard.log[-1]["confirmed"] = False
    return guard.log if guard else None
