import csv
import hmac
import io
import json
import os
import secrets
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from flask import (
    Flask, Response, abort, flash, redirect, render_template_string,
    request, session, url_for,
)
from ortools.sat.python import cp_model

DAYS = {"Mon": 0, "Tue": 1, "Thu": 3, "Fri": 4, "Sat": 5}
ROLE_NAMES = (
    "Pre-tour duties", "Station", "Sign", "Orientation", "Lead assignment",
    "Dance", "Huki Section A", "Huki Section B", "Huki Section C", "Canoe time",
)
AVAILABILITY = {
    "available": "Available",
    "off": "Day off",
    "absent": "Absent",
    "training_available": "Training · can work",
    "training_unavailable": "Training · unavailable",
}
ELIGIBLE_STATUSES = {"available", "training_available"}
DB_PATH = os.environ.get("ROTATION_DB", "guide_rotation.sqlite3")
MANAGER = os.environ["ROTATION_MANAGER"]
TEAM = os.environ["ROTATION_TEAM"]
SECRET = os.environ["ROTATION_SECRET"]
if not MANAGER or not TEAM or MANAGER == TEAM or len(SECRET) < 32:
    raise RuntimeError("Set distinct passphrases and a session secret of at least 32 characters.")

app = Flask(__name__)
app.config.update(
    SECRET_KEY=SECRET,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("ROTATION_LOCAL") != "1",
)


def new_role(name):
    return {"name": name, "counts": dict.fromkeys(DAYS, 0), "qualified": None}


def init_db():
    initial = {
        "revision": 0,
        "guides": {},
        "roles": {str(i): new_role(name) for i, name in enumerate(ROLE_NAMES)},
        "weeks": {},
    }
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS data (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO data VALUES (1, ?)", (json.dumps(initial),))


init_db()


def get_week(data, monday):
    return data["weeks"].setdefault(monday, {"availability": {}, "assignments": {}})


def required_slots(data):
    return {
        f"{day}/{role_id}/{number}": (day, role_id, number)
        for day in DAYS
        for role_id, role in data["roles"].items()
        for number in range(1, role["counts"][day] + 1)
    }


def label(data, key):
    day, role_id, number = key.split("/")
    return f"{day} · {data['roles'][role_id]['name']} #{number}"


def availability(week, guide, day):
    return week["availability"].get(guide, {}).get(day, "available")


def eligible(data, week, guide, day, role_id):
    allowed = data["roles"][role_id]["qualified"]
    return (
        data["guides"][guide]["active"]
        and availability(week, guide, day) in ELIGIBLE_STATUSES
        and (allowed is None or guide in allowed)
    )


def assignment_problem(data, week, slots, assignments, key, guide):
    if key not in slots:
        return "This slot is outside the current staffing requirements."
    day, role_id, _ = slots[key]
    if not eligible(data, week, guide, day, role_id):
        return "This guide is inactive, unavailable, or ineligible for this role."
    for other, entry in assignments.items():
        if other == key or other not in slots or entry["guide"] != guide:
            continue
        other_day, other_role, _ = slots[other]
        if other_day == day:
            return "This guide already has a role that day."
        if other_role == role_id:
            return "This guide already has this role that week."
    return ""


def generate(data, week, slots):
    if not slots:
        raise ValueError("Enter required staffing counts before generating a schedule.")
    locked = {
        key: entry for key, entry in week["assignments"].items() if entry["locked"]
    }
    for key, entry in locked.items():
        problem = assignment_problem(data, week, slots, locked, key, entry["guide"])
        if problem:
            raise ValueError(f"Resolve the lock on {label(data, key)}. {problem}")

    model = cp_model.CpModel()
    choices = {}
    by_slot = {key: [] for key in slots}
    by_day = {}
    by_role = {}
    by_guide = {}
    for key, (day, role_id, _) in slots.items():
        for guide in data["guides"]:
            if not eligible(data, week, guide, day, role_id):
                continue
            choice = model.new_bool_var(f"{key}/{guide}")
            choices[key, guide] = choice
            by_slot[key].append(choice)
            by_day.setdefault((guide, day), []).append(choice)
            by_role.setdefault((guide, role_id), []).append(choice)
            by_guide.setdefault(guide, []).append(choice)

    for group in (by_slot, by_day, by_role):
        for variables in group.values():
            if variables:
                model.add_at_most_one(variables)
    for key, entry in locked.items():
        model.add(choices[key, entry["guide"]] == 1)

    # Squared workloads favor an even spread when coverage is equal.
    costs = []
    max_load = len(DAYS)
    for guide, variables in by_guide.items():
        load = model.new_int_var(0, max_load, f"load/{guide}")
        cost = model.new_int_var(0, max_load ** 2, f"cost/{guide}")
        model.add(load == sum(variables))
        model.add_element(load, [i ** 2 for i in range(max_load + 1)], cost)
        costs.append(cost)
    coverage_weight = max_load ** 2 * len(costs) + 1
    model.maximize(coverage_weight * sum(choices.values()) - sum(costs))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 8
    solver.parameters.num_search_workers = 4
    result = solver.solve(model)
    if result not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError("The solver returned no schedule. Your current assignments were kept.")

    generated = {
        key: {"guide": guide, "locked": key in locked}
        for (key, guide), choice in choices.items()
        if solver.value(choice)
    }
    week["assignments"] = generated
    missing = len(slots) - len(generated)
    if result == cp_model.OPTIMAL:
        if missing:
            return f"Complete coverage is impossible under the current rules. At least {missing} slot(s) must remain open."
        return "All slots filled with balanced workloads."
    if missing:
        return f"{missing} slot(s) are open. The solver reached its limit before proving whether full coverage is possible."
    return "All slots filled. The solver reached its limit before proving the workload balance was optimal."


def apply_change(data, week):
    form = request.form
    action = form["action"]
    guides = data["guides"]
    roles = data["roles"]
    assignments = week["assignments"]
    if action in ("guide", "role"):
        name = form["name"].strip()
        if not name:
            raise ValueError("Enter a name.")
        records = guides if action == "guide" else roles
        record_id = form.get("id") or secrets.token_hex(12)
        if form.get("id") and record_id not in records:
            raise ValueError("That record no longer exists.")
        if action == "guide":
            records[record_id] = {"name": name, "active": "active" in form}
        else:
            counts = {day: int(form.get(day) or 0) for day in DAYS}
            if min(counts.values()) < 0:
                raise ValueError("Slot counts must be zero or greater.")
            qualified = None
            if "restricted" in form:
                qualified = [guide for guide in form.getlist("qualified") if guide in guides]
            records[record_id] = {"name": name, "counts": counts, "qualified": qualified}
        return "Saved."

    if action == "availability":
        guide = form["id"]
        if guide not in guides:
            raise ValueError("That guide no longer exists.")
        statuses = {day: form[day] for day in DAYS}
        if any(status not in AVAILABILITY for status in statuses.values()):
            raise ValueError("Choose a valid availability status.")
        week["availability"][guide] = statuses
        return "Availability saved."

    slots = required_slots(data)
    if action == "generate":
        return generate(data, week, slots)

    key = form.get("slot")
    if action == "unlock" and key in assignments:
        assignments[key]["locked"] = False
        return "Assignment unlocked."
    if action == "clear" and key in assignments:
        del assignments[key]
        return "Assignment cleared."
    if action != "assignment" or key not in slots:
        raise ValueError("That slot no longer exists.")
    guide = form.get("guide")
    if guide not in guides:
        raise ValueError("Select a guide, or use Clear to open the slot.")
    problem = assignment_problem(data, week, slots, assignments, key, guide)
    if problem:
        raise ValueError(problem)
    assignments[key] = {"guide": guide, "locked": "locked" in form}
    return "Assignment saved."


def spreadsheet_text(value):
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


@app.route("/", methods=["GET", "POST"])
def index():
    try:
        selected = date.fromisoformat(request.args.get("week", date.today().isoformat()))
        monday_date = selected - timedelta(days=selected.weekday())
        dates = {day: monday_date + timedelta(days=offset) for day, offset in DAYS.items()}
    except (ValueError, OverflowError):
        abort(400)
    monday = monday_date.isoformat()
    if request.method == "POST":
        token = session.get("csrf")
        if not token or not hmac.compare_digest(token, request.form.get("csrf", "").encode().hex()):
            abort(403)
        action = request.form.get("action")
        if action == "login":
            entered = request.form.get("password", "").encode()
            if hmac.compare_digest(entered, MANAGER.encode()):
                access = "manager"
            elif hmac.compare_digest(entered, TEAM.encode()):
                access = "team"
            else:
                flash("Passphrase not recognized.")
                return redirect(url_for("index", week=monday))
            session.clear()
            session["access"] = access
            return redirect(url_for("index", week=monday))
        if action == "logout":
            session.clear()
            return redirect(url_for("index"))
        if session.get("access") != "manager":
            abort(403)
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=15)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                data = json.loads(db.execute("SELECT body FROM data WHERE id = 1").fetchone()[0])
                if request.form.get("revision") != str(data["revision"]):
                    raise ValueError("Another edit was saved. Review the refreshed page and try again.")
                message = apply_change(data, get_week(data, monday))
                data["revision"] += 1
                db.execute("UPDATE data SET body = ? WHERE id = 1", (json.dumps(data),))
            flash(message)
        except ValueError as error:
            flash(str(error))
        except sqlite3.OperationalError:
            flash("The schedule could not be saved. Try again after the current update finishes.")
        return redirect(url_for("index", week=monday))

    csrf = session.setdefault("csrf", secrets.token_hex(24).encode().hex())
    access = session.get("access")
    if not access:
        return render_template_string(PAGE, access=None, csrf=bytes.fromhex(csrf).decode())

    with closing(sqlite3.connect(DB_PATH)) as db:
        data = json.loads(db.execute("SELECT body FROM data WHERE id = 1").fetchone()[0])
    week = get_week(data, monday)
    slots = required_slots(data)
    assignments = week["assignments"]
    groups = {day: [] for day in DAYS}
    by_guide = {guide: {} for guide in data["guides"]}
    for key, (day, role_id, number) in slots.items():
        entry = assignments.get(key)
        issue = assignment_problem(data, week, slots, assignments, key, entry["guide"]) if entry else ""
        role = data["roles"][role_id]["name"]
        row = dict(key=key, role=role, number=number, entry=entry, issue=issue)
        groups[day].append(row)
        if entry:
            by_guide[entry["guide"]].setdefault(day, []).append(row)

    if request.args.get("export") == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Date", "Day", "Role", "Slot", "Guide", "Status", "Locked"])
        for day, rows in groups.items():
            for row in rows:
                entry = row["entry"]
                guide = data["guides"][entry["guide"]]["name"] if entry else ""
                status = "Needs review" if row["issue"] else "Assigned" if entry else "Open"
                writer.writerow([
                    dates[day].isoformat(), day, spreadsheet_text(row["role"]), row["number"],
                    spreadsheet_text(guide), status, "Yes" if entry and entry["locked"] else "",
                ])
        return Response(
            "\ufeff" + output.getvalue(),
            content_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="guide-rotation-{monday}.csv"'},
        )

    return render_template_string(
        PAGE, access=access, csrf=bytes.fromhex(csrf).decode(), data=data, monday=monday,
        dates=dates, groups=groups, by_guide=by_guide, statuses=AVAILABILITY,
        selected_availability=week["availability"], label=lambda key: label(data, key),
        active_guides=sorted(data["guides"].items(), key=lambda item: item[1]["name"].casefold()),
        open_slots=len(slots.keys() - assignments.keys()),
        outside={key: value for key, value in assignments.items() if key not in slots},
        has_slots=bool(slots),
    )


PAGE = """
<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Guide Rotation</title>
<style>
  :root { font: 16px system-ui; color: #183436; background: #edf3ef }
  * { box-sizing: border-box }
  body { max-width: 76rem; margin: 2rem auto; padding: 0 1rem 3rem }
  h1, h2, h3 { line-height: 1.15 }
  header, .panel, details { background: white; border: 1px solid #cbdbd5;
    border-radius: .8rem; padding: 1rem; margin: 1rem 0 }
  header { background: #173f3d; color: white }
  a { color: #14604f }
  button, input, select { font: inherit; padding: .35rem .5rem; border: 1px solid #93aaa3;
    border-radius: .35rem; background: white; color: #183436 }
  button { cursor: pointer }
  .primary { background: #166657; color: white; border-color: #166657 }
  form.row, .controls { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem }
  .controls form { margin: 0 }
  summary { font-weight: 700; cursor: pointer }
  label { display: inline-flex; align-items: center; gap: .25rem }
  table { border-collapse: collapse; width: 100% }
  td, th { text-align: left; padding: .5rem; border-bottom: 1px solid #e0ebe5; vertical-align: top }
  .scroll { overflow-x: auto }
  .notice { background: #fff3d2; border-radius: .4rem; padding: .65rem }
  .muted { color: #466460 }
  input[type=number] { width: 4rem }
  fieldset { border: 1px solid #cbdbd5; border-radius: .4rem; margin: .5rem 0 }
</style>
{% macro fields(action) %}
<input type="hidden" name="csrf" value="{{ csrf }}">
<input type="hidden" name="action" value="{{ action }}">
{% if data is defined %}<input type="hidden" name="revision" value="{{ data.revision }}">{% endif %}
{% endmacro %}
<header><h1>Guide Rotation</h1></header>
{% for message in get_flashed_messages() %}<p role="status" class="notice">{{ message }}</p>{% endfor %}
{% if not access %}
<section class="panel">
  <form class="row" method="post">{{ fields('login') }}
    <label>Team or manager passphrase <input name="password" type="password" required></label>
    <button class="primary">Sign in</button>
  </form>
</section>
{% else %}
<section class="panel controls">
  <form class="row" method="get">
    <label>Week of <input type="date" name="week" value="{{ monday }}" required></label>
    <button>View week</button>
  </form>
  <a href="{{ url_for('index', week=monday, export='csv') }}">Download CSV</a>
  {% if access == 'manager' %}
  <form method="post">{{ fields('generate') }}<button class="primary">Generate schedule</button></form>
  {% endif %}
  <form method="post">{{ fields('logout') }}<button>Sign out</button></form>
</section>
{% if access == 'manager' %}
<details {% if not has_slots or not data.guides %}open{% endif %}>
  <summary>Manager setup</summary>
  <h3>Guide roster</h3>
  {% for id, guide in active_guides %}
  <form class="row" method="post">{{ fields('guide') }}
    <input type="hidden" name="id" value="{{ id }}">
    <input name="name" aria-label="Guide name" value="{{ guide.name }}" required>
    <label><input type="checkbox" name="active" {% if guide.active %}checked{% endif %}> Active</label>
    <button>Save guide</button>
  </form>
  {% endfor %}
  <form class="row" method="post">{{ fields('guide') }}
    <input name="name" aria-label="New guide name" placeholder="Guide name" required>
    <input type="hidden" name="active" value="1"><button>Add guide</button>
  </form>
  <h3>Roles and recurring daily staffing</h3>
  {% for id, role in data.roles.items() %}
  <form method="post">{{ fields('role') }}
    <input type="hidden" name="id" value="{{ id }}">
    <fieldset>
      <legend>{{ role.name }}</legend>
      <div class="controls">
        <input name="name" aria-label="Role name" value="{{ role.name }}" required>
        {% for day in dates %}
        <label>{{ day }} <input type="number" min="0" name="{{ day }}" value="{{ role.counts[day] }}" required></label>
        {% endfor %}
        <button>Save role</button>
      </div>
      <details>
        <summary>Qualifications{% if role.qualified is not none %} · restricted{% endif %}</summary>
        <label><input type="checkbox" name="restricted" {% if role.qualified is not none %}checked{% endif %}> Restrict to selected guides</label>
        {% for id, guide in active_guides %}
        <label><input type="checkbox" name="qualified" value="{{ id }}"
          {% if role.qualified is not none and id in role.qualified %}checked{% endif %}> {{ guide.name }}</label>
        {% endfor %}
      </details>
    </fieldset>
  </form>
  {% endfor %}
  <form class="row" method="post">{{ fields('role') }}
    <input name="name" aria-label="New role name" placeholder="Role name" required><button>Add role</button>
  </form>
</details>
<details>
  <summary>Availability for the week of {{ monday }}</summary>
  {% for id, guide in active_guides if guide.active %}
  <form class="row" method="post">{{ fields('availability') }}
    <input type="hidden" name="id" value="{{ id }}">
    <strong>{{ guide.name }}</strong>
    {% for day in dates %}
    <label>{{ day }} <select name="{{ day }}">
      {% for value, name in statuses.items() %}
      <option value="{{ value }}" {% if selected_availability.get(id, {}).get(day, 'available') == value %}selected{% endif %}>{{ name }}</option>
      {% endfor %}
    </select></label>
    {% endfor %}
    <button>Save availability</button>
  </form>
  {% else %}<p>Add an active guide to set availability.</p>{% endfor %}
</details>
{% endif %}
<section class="panel">
  <h2>Schedule by day</h2>
  {% if not has_slots %}<p>There are no required slots yet.</p>{% else %}<p>{{ open_slots }} open slot(s)</p>{% endif %}
  {% if outside %}
  <div class="notice">
    <strong>Assignments outside current staffing requirements</strong>
    {% for key, entry in outside.items() %}
    <p>{{ label(key) }} · {{ data.guides[entry.guide].name }}{% if entry.locked %} · Locked{% endif %}</p>
    {% if access == 'manager' %}
    <form method="post">{{ fields('clear') }}
      <input type="hidden" name="slot" value="{{ key }}"><button>Clear assignment</button>
    </form>
    {% endif %}
    {% endfor %}
  </div>
  {% endif %}
  {% for day, rows in groups.items() %}
  <h3>{{ dates[day].strftime('%A, %b %d') }}</h3>
  {% if not rows %}<p class="muted">No required roles.</p>{% else %}
  <div class="scroll"><table>
    <thead><tr><th>Role</th><th>Assignment</th></tr></thead>
    <tbody>
    {% for row in rows %}
    <tr>
      <td>{{ row.role }} #{{ row.number }}</td>
      <td>
      {% if row.issue %}<p class="notice">{{ row.issue }}</p>{% endif %}
      {% if access == 'manager' %}
        <div class="controls">
        <form class="row" method="post">{{ fields('assignment') }}
          <input type="hidden" name="slot" value="{{ row.key }}">
          <select name="guide" aria-label="Guide for {{ row.role }} on {{ day }}" required>
            <option value="">Open</option>
            {% for id, guide in active_guides if guide.active or (row.entry and row.entry.guide == id) %}
            <option value="{{ id }}" {% if row.entry and row.entry.guide == id %}selected{% endif %}>{{ guide.name }}</option>
            {% endfor %}
          </select>
          <label><input type="checkbox" name="locked" {% if row.entry and row.entry.locked %}checked{% endif %}> Lock</label>
          <button>Save</button>
        </form>
        {% if row.entry %}
        <form method="post">{{ fields('clear') }}
          <input type="hidden" name="slot" value="{{ row.key }}"><button>Clear</button>
        </form>
        {% if row.entry.locked and row.issue %}
        <form method="post">{{ fields('unlock') }}
          <input type="hidden" name="slot" value="{{ row.key }}"><button>Unlock</button>
        </form>
        {% endif %}
        {% endif %}
        </div>
      {% elif row.entry %}
        {{ data.guides[row.entry.guide].name }}{% if row.entry.locked %} · Locked{% endif %}
      {% else %}Open{% endif %}
      </td>
    </tr>
    {% endfor %}
    </tbody>
  </table></div>
  {% endif %}
  {% endfor %}
</section>
<section class="panel">
  <h2>Schedule by guide</h2>
  <div class="scroll"><table>
    <thead><tr><th>Guide</th>{% for day in dates %}<th>{{ day }}</th>{% endfor %}</tr></thead>
    <tbody>
    {% for id, guide in active_guides if guide.active or by_guide[id] %}
    <tr><th scope="row">{{ guide.name }}</th>
      {% for day in dates %}
      <td>{% for row in by_guide[id].get(day, []) %}
        {{ row.role }}{% if row.issue %} · Review{% endif %}{% if not loop.last %}<br>{% endif %}
        {% else %}—{% endfor %}</td>
      {% endfor %}
    </tr>
    {% else %}<tr><td colspan="6">No guides entered.</td></tr>{% endfor %}
    </tbody>
  </table></div>
</section>
{% endif %}
</html>
"""