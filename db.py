
import sqlite3
from pathlib import Path

# Store the database in the project folder
DB_PATH = Path(__file__).resolve().parent / "faultsense.db"


def init_db():
    """Create the predictions table if it does not exist."""

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            machine_type TEXT NOT NULL,
            air_temp REAL,
            process_temp REAL,
            rpm INTEGER,
            torque REAL,
            tool_wear INTEGER,
            failure_pred INTEGER CHECK(failure_pred IN (0, 1)),
            probability REAL
        )
    """)

    conn.commit()
    conn.close()


def log_prediction(machine_type, air_temp, process_temp,
                   rpm, torque, tool_wear, failure_pred, probability):
    """Save one machine prediction in the database."""

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        INSERT INTO predictions
        (machine_type, air_temp, process_temp, rpm,
         torque, tool_wear, failure_pred, probability)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        str(machine_type),
        float(air_temp),
        float(process_temp),
        int(rpm),
        float(torque),
        int(tool_wear),
        int(failure_pred),
        float(probability)
    ))

    conn.commit()
    conn.close()


def get_history(limit=50):
    """Get the latest prediction records."""

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.execute("""
        SELECT id, created_at, machine_type, air_temp,
               process_temp, rpm, torque, tool_wear,
               failure_pred, probability
        FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (int(limit),))

    records = cursor.fetchall()
    conn.close()

    return records


def failure_rate_by_type():
    """Calculate failure percentage for each machine type."""

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.execute("""
        SELECT machine_type,
               COUNT(*) AS total_predictions,
               ROUND(100.0 * SUM(failure_pred) / COUNT(*), 2)
                   AS failure_percentage
        FROM predictions
        GROUP BY machine_type
        ORDER BY machine_type
    """)

    results = cursor.fetchall()
    conn.close()

    return results
