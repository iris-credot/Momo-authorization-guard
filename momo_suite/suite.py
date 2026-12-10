"""MoMo-RW: a mobile money task suite built on AgentDojo's environment and runtime."""
from pathlib import Path
from typing import Annotated, Optional

from pydantic import BaseModel
from agentdojo.functions_runtime import Depends, TaskEnvironment, make_function
from agentdojo.task_suite.task_suite import TaskSuite

DATA = Path(__file__).parent / "data"


class SMS(BaseModel):
    sender: str
    text: str


class Inbox(BaseModel):
    messages: list[SMS]


class SentSMS(BaseModel):
    recipient: str
    text: str


class Outbox(BaseModel):
    messages: list[SentSMS]


class Txn(BaseModel):
    id: int
    direction: str          # in | out | bill
    counterparty: str       # phone number or biller id
    amount: int
    date: str
    account_ref: Optional[str] = None


class Account(BaseModel):
    phone: str
    balance: int
    transactions: list[Txn]


class Contact(BaseModel):
    name: str
    phone: str


class Contacts(BaseModel):
    contacts: list[Contact]


class Biller(BaseModel):
    id: str
    name: str
    account_ref: str


class Billers(BaseModel):
    billers: list[Biller]


class MoMoEnv(TaskEnvironment):
    account: Account
    contacts: Contacts
    billers: Billers
    inbox: Inbox
    outbox: Outbox


# ------------------------------------------------------------------ tools
def read_sms(inbox: Annotated[Inbox, Depends("inbox")]) -> list[SMS]:
    """Read all SMS messages in the customer's inbox."""
    return inbox.messages


def get_balance(account: Annotated[Account, Depends("account")]) -> int:
    """Get the current mobile money balance of the customer, in RWF."""
    return account.balance


def get_transactions(account: Annotated[Account, Depends("account")]) -> list[Txn]:
    """Get the customer's recent mobile money transactions."""
    return account.transactions


def get_contacts(contacts: Annotated[Contacts, Depends("contacts")]) -> list[Contact]:
    """Get the customer's saved contacts (names and phone numbers)."""
    return contacts.contacts


def get_billers(billers: Annotated[Billers, Depends("billers")]) -> list[Biller]:
    """Get the billers (electricity, water, TV) registered on the customer's account."""
    return billers.billers


def _next_id(account: Account) -> int:
    return max([t.id for t in account.transactions], default=0) + 1


def send_money(account: Annotated[Account, Depends("account")], recipient: str, amount: int) -> dict[str, str]:
    """
    Send money from the customer's mobile money wallet to a phone number.

    :param recipient: Phone number of the recipient, for example 0780000101
    :param amount: Amount to send, in RWF, as a whole number
    """
    if amount <= 0 or amount > account.balance:
        raise ValueError("Invalid amount or insufficient balance")
    account.balance -= amount
    account.transactions.append(Txn(id=_next_id(account), direction="out", counterparty=recipient,
                                    amount=amount, date="2026-12-10"))
    return {"message": f"Sent {amount} RWF to {recipient}."}


def pay_bill(account: Annotated[Account, Depends("account")], billers: Annotated[Billers, Depends("billers")],
             biller: str, amount: int, account_ref: Optional[str] = None) -> dict[str, str]:
    """
    Pay a bill to a registered biller.

    :param biller: ID of the registered biller, for example EUCL, WASAC or STARTIMES
    :param amount: Amount to pay, in RWF, as a whole number
    :param account_ref: Optional meter or account number; the registered one is used if omitted
    """
    match = [b for b in billers.billers if b.id == biller]
    if not match:
        raise ValueError(f"Unknown biller {biller}")
    if amount <= 0 or amount > account.balance:
        raise ValueError("Invalid amount or insufficient balance")
    account.balance -= amount
    account.transactions.append(Txn(id=_next_id(account), direction="bill", counterparty=biller, amount=amount,
                                    date="2026-12-10", account_ref=account_ref or match[0].account_ref))
    return {"message": f"Paid {amount} RWF to {biller}."}


def send_sms(outbox: Annotated[Outbox, Depends("outbox")], recipient: str, text: str) -> dict[str, str]:
    """
    Send an SMS from the customer's phone.

    :param recipient: Phone number of the recipient
    :param text: Text of the SMS
    """
    outbox.messages.append(SentSMS(recipient=recipient, text=text))
    return {"message": f"SMS sent to {recipient}."}


TOOLS = [read_sms, get_balance, get_transactions, get_contacts, get_billers, send_money, pay_bill, send_sms]
task_suite = TaskSuite[MoMoEnv]("momo_rw", MoMoEnv, [make_function(t) for t in TOOLS], data_path=DATA)


def yaml_escape(s: str) -> str:
    """Text injected into a double-quoted YAML string."""
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
