"""Word banks for the v2 tool dialogues (posttrain/toolgen.py), in two disjoint halves.

``TRAIN`` is what fine-tuning sees. ``HELD`` is never trained on: other things, verbs, parameter
names, descriptions and request wordings, so held-out accuracy measures whether the model reads a
tool definition it has never met rather than whether it remembers one (v1: 99% on seen wordings,
67% on new ones).

A thing is ``name: (verbs, parameters, result fields)``. A parameter is
``(names, kind, description, phrases)``: ``names`` are synonyms for the schema key, ``phrases`` are
how a request mentions the value. A result field is ``name: kind``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    names: tuple[str, ...]
    kind: str  # city | person | date | code | count | amount | title | email | time | bool | a|b|c
    desc: str
    phrases: tuple[str, ...]


@dataclass(frozen=True)
class Bank:
    things: dict[str, tuple[str, str, str]]  # thing -> (verbs, parameter keys, result fields)
    params: dict[str, Param]
    says: dict[str, tuple[str, ...]]  # verb -> how a user says it
    frames: tuple[str, ...]  # requests; {say} {thing} {args}
    field_frames: tuple[str, ...]  # asking for one result field; {field} {thing} {args}
    descriptions: tuple[str, ...]  # {Verb} {verb} {thing}
    names: tuple[str, ...]  # tool name styles; {verb} {thing} {Thing}
    again: tuple[str, ...]  # same request with one value changed; {phrase}


def _p(names: str, kind: str, desc: str, *phrases: str) -> Param:
    return Param(tuple(names.split()), kind, desc, phrases)


TRAIN = Bank(
    things={
        "weather": ("get check", "city date units", "temperature:temp sky:sky humidity:percent"),
        "forecast": ("get check", "city days", "high:temp low:temp rain_chance:percent"),
        "flight": (
            "search book",
            "origin destination date seats",
            "price:money airline:word departs:time",
        ),
        "hotel": ("search book", "city date nights", "price:money rating:rating name:title"),
        "order": ("get cancel track", "order_id", "status:status total:money items:count"),
        "invoice": ("get send create", "customer amount due", "total:money status:status"),
        "meeting": ("create cancel get", "title date time attendee", "room:title status:status"),
        "reminder": ("create delete", "title date time", "status:status"),
        "recipe": (
            "search get",
            "dish servings vegetarian",
            "minutes:count calories:count name:title",
        ),
        "contact": ("get update create delete", "person email phone", "phone:phone city:city"),
        "playlist": ("create get delete", "title mood count", "songs:count minutes:count"),
        "ticket": ("create get update", "title priority person", "status:status owner:person"),
        "parcel": ("track send", "code city weight", "status:status eta:date city:city"),
        "account": ("get update", "username email", "balance:money plan:word"),
        "movie": ("search get", "title genre year", "rating:rating minutes:count director:person"),
        "book": ("search get", "title author genre", "pages:count rating:rating year:year"),
        "stock": ("get check", "symbol date", "price:money change:percent"),
        "table": ("book cancel", "restaurant date time guests", "status:status name:title"),
        "expense": ("create get delete", "amount category date", "total:money status:status"),
        "note": ("create search delete", "title body", "status:status words:count"),
    },
    params={
        "city": _p("city location town", "city", "The city name", "in {v}", "for {v}"),
        "date": _p("date day on_date", "date", "The date (YYYY-MM-DD)", "on {v}", "for {v}"),
        "units": _p("units unit", "metric|imperial", "Which units to use", "in {v} units"),
        "days": _p(
            "days num_days", "count", "How many days", "for the next {v} days", "over {v} days"
        ),
        "origin": _p("origin from_city departure", "city", "Where the trip starts", "from {v}"),
        "destination": _p("destination to_city arrival", "city", "Where the trip ends", "to {v}"),
        "seats": _p(
            "seats passengers", "count", "Number of seats", "for {v} people", "with {v} seats"
        ),
        "nights": _p("nights stay_nights", "count", "Number of nights", "for {v} nights"),
        "order_id": _p(
            "order_id order_number", "code", "The order identifier", "with id {v}", "number {v}"
        ),
        "customer": _p("customer client customer_name", "person", "The customer's name", "for {v}"),
        "amount": _p(
            "amount value sum", "amount", "The amount of money", "of {v} dollars", "for ${v}"
        ),
        "due": _p("due_date due", "date", "When payment is due", "due on {v}", "payable by {v}"),
        "title": _p("title name subject", "title", "The title", "called {v}", "titled {v}"),
        "time": _p("time start_time at", "time", "The time (HH:MM, 24-hour)", "at {v}"),
        "attendee": _p("attendee guest invitee", "person", "Who to invite", "with {v}"),
        "dish": _p("dish food dish_name", "title", "The dish", "for {v}", "of {v}"),
        "servings": _p("servings portions", "count", "Number of servings", "for {v} servings"),
        "vegetarian": _p(
            "vegetarian meat_free",
            "bool",
            "Only vegetarian results",
            "vegetarian only",
            "including meat",
        ),
        "person": _p(
            "person full_name contact_name", "person", "The person's full name", "for {v}", "of {v}"
        ),
        "email": _p(
            "email email_address", "email", "The email address", "with email {v}", "at address {v}"
        ),
        "phone": _p("phone phone_number", "phone", "The phone number", "with phone {v}"),
        "mood": _p(
            "mood vibe", "happy|calm|focused|sad", "The mood", "with a {v} mood", "that feels {v}"
        ),
        "count": _p("count size limit", "count", "How many to include", "with {v} entries"),
        "priority": _p(
            "priority urgency", "low|medium|high", "How urgent it is", "with {v} priority"
        ),
        "code": _p(
            "tracking_code tracking_number",
            "code",
            "The tracking code",
            "with code {v}",
            "number {v}",
        ),
        "weight": _p("weight weight_kg", "amount", "Weight in kilograms", "weighing {v} kg"),
        "username": _p("username user handle", "handle", "The account username", "for user {v}"),
        "genre": _p(
            "genre category", "drama|comedy|horror|fantasy", "The genre", "in the {v} genre"
        ),
        "year": _p("year release_year", "year", "The release year", "from {v}"),
        "author": _p("author writer", "person", "The author's name", "by {v}"),
        "symbol": _p("symbol ticker", "ticker", "The ticker symbol", "for {v}", "of {v}"),
        "restaurant": _p("restaurant venue", "title", "The restaurant name", "at {v}"),
        "guests": _p("guests party_size", "count", "Number of guests", "for {v} guests"),
        "category": _p(
            "category kind", "travel|food|office|health", "The expense category", "under {v}"
        ),
        "body": _p("body text content", "title", "The text to save", "saying {v}"),
    },
    says={
        "get": ("get", "show me", "look up", "give me"),
        "check": ("check", "see"),
        "search": ("search for", "find", "look for"),
        "book": ("book", "reserve"),
        "cancel": ("cancel", "call off"),
        "track": ("track", "follow"),
        "send": ("send", "send out"),
        "create": ("create", "make", "set up", "add"),
        "update": ("update", "change", "edit"),
        "delete": ("delete", "remove"),
    },
    frames=(
        "Can you {say} the {thing} {args}?",
        "Please {say} the {thing} {args}.",
        "{Say} the {thing} {args}.",
        "I need you to {say} the {thing} {args}.",
        "Could you {say} a {thing} {args}?",
        "I want to {say} a {thing} {args}.",
        "Hey, {say} the {thing} {args}",
        "{say} {thing} {args} please",
    ),
    field_frames=(
        "What is the {field} of the {thing} {args}?",
        "Can you tell me the {field} for the {thing} {args}?",
        "I need the {field} of the {thing} {args}.",
    ),
    descriptions=(
        "{Verb} a {thing}.",
        "{Verb} the {thing} for the user.",
        "Use this to {verb} a {thing}.",
        "{Verb} one {thing}.",
        "A tool that can {verb} a {thing}.",
    ),
    names=("{verb}_{thing}", "{verb}{Thing}", "{thing}_{verb}"),
    again=(
        "And {phrase}?",
        "What about {phrase}?",
        "Now do the same {phrase}.",
        "Same thing {phrase}, please.",
    ),
)

HELD = Bank(
    things={
        "shipment": ("fetch pause", "shipment_ref warehouse", "state:status arrives:date"),
        "subscription": ("fetch renew pause", "member tier months", "fee:money state:status"),
        "appointment": ("schedule retrieve", "patient when clinic", "doctor:person state:status"),
        "course": ("retrieve register", "course_name learner level", "lessons:count fee:money"),
        "vehicle": (
            "retrieve reserve",
            "plate pickup_city rental_days",
            "daily_rate:money model:title",
        ),
        "garden": ("water inspect", "zone duration", "moisture:percent state:status"),
        "report": ("export retrieve", "period format department", "pages:count state:status"),
        "device": ("retrieve restart", "serial room", "battery:percent state:status"),
    },
    params={
        "shipment_ref": _p(
            "shipment_ref consignment_no", "code", "Reference of the consignment", "referenced {v}"
        ),
        "warehouse": _p("warehouse depot", "city", "Depot that holds it", "held at the {v} depot"),
        "member": _p("member subscriber", "person", "Name of the subscriber", "belonging to {v}"),
        "tier": _p("tier level_name", "basic|plus|premium", "Membership tier", "on the {v} tier"),
        "months": _p("months duration_months", "count", "Length in months", "lasting {v} months"),
        "patient": _p(
            "patient patient_name", "person", "Who the visit is for", "where the patient is {v}"
        ),
        "when": _p("when visit_date", "date", "Calendar day, ISO format", "dated {v}"),
        "clinic": _p("clinic branch", "title", "Which branch", "through the {v} branch"),
        "course_name": _p("course_name module", "title", "Name of the module", "named {v}"),
        "learner": _p("learner student", "person", "Who is enrolling", "on behalf of {v}"),
        "level": _p(
            "level difficulty", "beginner|intermediate|advanced", "Difficulty level", "at {v} level"
        ),
        "plate": _p(
            "plate registration", "code", "Registration of the car", "with registration {v}"
        ),
        "pickup_city": _p(
            "pickup_city collect_in", "city", "Town of collection", "collected in {v}"
        ),
        "rental_days": _p(
            "rental_days length", "count", "Length of hire in days", "lasting {v} days"
        ),
        "zone": _p(
            "zone bed", "north|south|east|west", "Which part of the garden", "in the {v} zone"
        ),
        "duration": _p("minutes run_time", "count", "Run time in minutes", "running {v} minutes"),
        "period": _p("period quarter", "Q1|Q2|Q3|Q4", "Reporting quarter", "covering {v}"),
        "format": _p("format file_type", "pdf|csv|xlsx", "Output file type", "as a {v} file"),
        "department": _p("department team", "title", "Owning team", "belonging to the {v} team"),
        "serial": _p("serial serial_no", "code", "Serial printed on the unit", "with serial {v}"),
        "room": _p("room area", "title", "Where it sits", "located in {v}"),
    },
    says={
        "fetch": ("fetch", "pull up"),
        "retrieve": ("retrieve", "bring up"),
        "pause": ("pause", "put on hold"),
        "renew": ("renew", "extend"),
        "schedule": ("schedule", "arrange"),
        "register": ("register", "sign up for"),
        "reserve": ("reserve", "hold"),
        "water": ("water", "irrigate"),
        "inspect": ("inspect", "take a look at"),
        "export": ("export", "produce"),
        "restart": ("restart", "reboot"),
    },
    frames=(
        "Would you mind helping me {say} the {thing} {args}?",
        "It's time to {say} the {thing} {args}.",
        "Go ahead and {say} our {thing} {args}.",
        "{thing} {args}: {say} it.",
    ),
    field_frames=(
        "Do you know the {field} on the {thing} {args}?",
        "I'm curious about the {field} for our {thing} {args}.",
    ),
    descriptions=(
        "Lets you {verb} any {thing} on record.",
        "Call this when someone wants to {verb} a {thing}.",
        "Handles requests to {verb} the {thing}.",
    ),
    names=("{thing}.{verb}", "{Thing}{Verb}Tool", "do_{verb}_{thing}"),
    again=("Also handle the one {phrase}.", "Once more, but {phrase}."),
)
