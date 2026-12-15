import os
import secrets
from pathlib import Path

from flask import session

os.chdir(Path(__file__).resolve().parent)
os.environ["ROTATION_MANAGER"] = secrets.token_hex(32)
os.environ["ROTATION_TEAM"] = secrets.token_hex(32)
os.environ["ROTATION_SECRET"] = secrets.token_hex(32)

import guide_rotation

guide_rotation.PAGE = guide_rotation.PAGE.replace(
    """<form method="post">{{ fields('logout') }}<button>Sign out</button></form>""",
    "",
)

app = guide_rotation.app


@app.before_request
def open_dashboard():
    session["access"] = "manager"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)