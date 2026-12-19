"""
ShopWise AI - Manage Smarter. Grow Better.

A complete business management app in ONE file.
Run locally with:   streamlit run app.py

Sections in this file (use Ctrl+F to jump to them):
  1. SETTINGS              5. AI (GROQ)
  2. DATABASE              6. PAGES (the 8 screens)
  3. SERVICES (LOGIC)      7. MAIN APP
  4. UI HELPERS, STYLES, CHARTS
"""

import html
import os
import random
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ==========================================================================
# 1. SETTINGS
# ==========================================================================
# Central settings for ShopWise AI. Change values here, not in many places.

class config:
    BASE_DIR = Path(__file__).resolve().parent

    # The SQLite database file. You can override the location with the
    # SHOPWISE_DB_PATH environment variable (the tests use this).
    DB_PATH = Path(os.environ.get("SHOPWISE_DB_PATH", BASE_DIR / "data" / "shopwise.db"))

    APP_NAME = "ShopWise AI"
    APP_TAGLINE = "Manage Smarter. Grow Better."
    APP_ICON = "🛒"
    CURRENCY = "Rs."

    ORDER_STATUSES = ["Pending", "Processing", "Completed", "Cancelled"]

    EXPENSE_CATEGORIES = [
        "Rent",
        "Salaries",
        "Electricity & Utilities",
        "Transport",
        "Marketing",
        "Packaging",
        "Supplies",
        "Repairs",
        "Other",
    ]

    # Groq AI models. The first one is tried first, the second is a backup.
    # You can override the model by adding GROQ_MODEL to your Streamlit secrets.
    GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
    GROQ_FALLBACK_MODEL = "llama-3.1-8b-instant"

    # Chart colours (used everywhere so the app looks consistent)
    COLORS = {
        "primary": "#0F766E",
        "accent": "#F59E0B",
        "blue": "#2563EB",
        "purple": "#7C3AED",
        "danger": "#DC2626",
        "green": "#16A34A",
        "muted": "#94A3B8",
    }


# ==========================================================================
# 2. DATABASE (SQLite)
# ==========================================================================
# Everything about the SQLite database in ONE file:
# connection helpers, table creation, demo data and backup/restore.

# ==========================================================================
# CONNECTION HELPERS
# ==========================================================================
# database/connection.py
# Opens SQLite connections and gives small helper functions for queries.
#
# Key ideas for beginners:
# - Every function opens a connection, does its work, then closes it.
# - db_session() is a "safe box": if anything fails inside it, ALL changes
#   made inside it are undone (rollback). This protects orders and stock.

def now_str() -> str:
    """Current date and time as text, e.g. '2026-12-19 17:30:00'."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today_str() -> str:
    """Today's date as text, e.g. '2026-12-19'."""
    return datetime.now().strftime("%Y-%m-%d")


def get_connection() -> sqlite3.Connection:
    """Open a new connection to the SQLite database."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # enforce table links
    return conn


@contextmanager
def db_session(immediate: bool = False):
    """
    Safe transaction.
    - Success: changes are saved (commit).
    - Error:   changes are undone (rollback) and the error is raised again.
    - immediate=True locks the database for writing straight away, so two
      people cannot sell the same last item at the same time.
    """
    conn = get_connection()
    try:
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fetch_all(sql: str, params: tuple = ()) -> list:
    """Run a SELECT and return a list of dictionaries."""
    conn = get_connection()
    try:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def fetch_one(sql: str, params: tuple = ()):
    """Run a SELECT and return the first row as a dictionary (or None)."""
    conn = get_connection()
    try:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def execute(sql: str, params: tuple = ()) -> int:
    """Run one INSERT/UPDATE/DELETE and return the last inserted id."""
    with db_session() as conn:
        cur = conn.execute(sql, params)
        return cur.lastrowid


def read_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a SELECT and return a pandas DataFrame (a table)."""
    conn = get_connection()
    try:
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()


# ==========================================================================
# TABLES (SCHEMA)
# ==========================================================================
# database/schema.py
# Creates all tables. Safe to run many times (IF NOT EXISTS).
#
# Table links (foreign keys):
#   orders.customer_id      -> customers.id   (customer deleted -> order kept)
#   order_items.order_id    -> orders.id      (order deleted -> its items deleted)
#   order_items.product_id  -> products.id    (product deleted -> history kept,
#                                              because we also save the name
#                                              and prices inside order_items)
#   stock_movements.product_id -> products.id

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    category        TEXT    NOT NULL DEFAULT 'General',
    cost_price      REAL    NOT NULL DEFAULT 0 CHECK (cost_price >= 0),
    sale_price      REAL    NOT NULL DEFAULT 0 CHECK (sale_price >= 0),
    stock           INTEGER NOT NULL DEFAULT 0 CHECK (stock >= 0),
    low_stock_level INTEGER NOT NULL DEFAULT 5 CHECK (low_stock_level >= 0),
    created_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    phone      TEXT DEFAULT '',
    email      TEXT DEFAULT '',
    address    TEXT DEFAULT '',
    notes      TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER REFERENCES customers(id) ON DELETE SET NULL,
    status      TEXT NOT NULL DEFAULT 'Pending'
                CHECK (status IN ('Pending','Processing','Completed','Cancelled')),
    total       REAL NOT NULL DEFAULT 0,
    notes       TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id     INTEGER NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    product_id   INTEGER REFERENCES products(id) ON DELETE SET NULL,
    product_name TEXT    NOT NULL,
    quantity     INTEGER NOT NULL CHECK (quantity > 0),
    unit_price   REAL    NOT NULL,
    unit_cost    REAL    NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS expenses (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        TEXT NOT NULL,
    category     TEXT NOT NULL DEFAULT 'Other',
    amount       REAL NOT NULL CHECK (amount >= 0),
    expense_date TEXT NOT NULL,
    notes        TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS stock_movements (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id INTEGER NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    change     INTEGER NOT NULL,
    reason     TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_created   ON orders(created_at);
CREATE INDEX IF NOT EXISTS idx_orders_customer  ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_items_order      ON order_items(order_id);
CREATE INDEX IF NOT EXISTS idx_expenses_date    ON expenses(expense_date);
CREATE INDEX IF NOT EXISTS idx_movements_prod   ON stock_movements(product_id);
"""

REQUIRED_TABLES = {
    "products",
    "customers",
    "orders",
    "order_items",
    "expenses",
    "stock_movements",
}


def init_db() -> None:
    """Create the tables if they do not exist yet."""
    conn = get_connection()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


# ==========================================================================
# DEMO DATA
# ==========================================================================
# database/seed.py
# Adds realistic DEMO data (products, customers, orders, expenses) so you can
# show the app to judges straight away. Only runs when the database is empty.

PRODUCTS = [
    # name, category, cost, sale price, opening stock, low-stock level
    ("Basmati Rice 5kg", "Grocery", 1450, 1650, 60, 10),
    ("Cooking Oil 1L", "Grocery", 520, 580, 80, 15),
    ("Tea Pack 475g", "Grocery", 640, 720, 50, 10),
    ("Sugar 1kg", "Grocery", 140, 160, 120, 20),
    ("Hand Soap", "Personal Care", 90, 130, 70, 15),
    ("Shampoo Bottle", "Personal Care", 280, 360, 45, 10),
    ("Notebook A4", "Stationery", 110, 160, 90, 20),
    ("Pen Pack (10)", "Stationery", 150, 220, 60, 10),
    ("Phone Charger", "Electronics", 350, 550, 30, 5),
    ("Earphones", "Electronics", 420, 690, 25, 5),
    ("Handmade Candle", "Home Made", 180, 350, 40, 8),
    ("Embroidered Scarf", "Home Made", 650, 1200, 20, 4),
]

CUSTOMERS = [
    ("Ayesha Khan", "0300-1112233", "ayesha@example.com", "Gulberg, Lahore"),
    ("Ahmed Raza", "0321-4455667", "ahmed@example.com", "DHA, Karachi"),
    ("Fatima Noor", "0333-7788990", "", "F-10, Islamabad"),
    ("Usman Ali", "0345-1239876", "usman@example.com", "Saddar, Rawalpindi"),
    ("Sana Malik", "0301-5556677", "", "Model Town, Lahore"),
    ("Bilal Hussain", "0312-9998877", "bilal@example.com", "Clifton, Karachi"),
    ("Hira Tariq", "0322-4443322", "", "Johar Town, Lahore"),
    ("Zain Abbas", "0334-6667788", "zain@example.com", "Hayatabad, Peshawar"),
]

# title, category, amount, days ago
EXPENSES = [
    ("Shop rent", "Rent", 25000, 28),
    ("Electricity bill", "Electricity & Utilities", 6500, 20),
    ("Delivery charges", "Transport", 1800, 14),
    ("Packaging bags", "Packaging", 1200, 10),
    ("Social media ads", "Marketing", 2500, 6),
    ("Helper salary", "Salaries", 15000, 3),
]


def seed_demo_data() -> bool:
    """Insert demo data. Returns True if data was added, False if DB not empty."""
    rng = random.Random(42)  # fixed seed -> same demo data every time
    now = datetime.now()

    with db_session(immediate=True) as conn:
        has_data = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        has_data += conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if has_data > 0:
            return False

        stamp = now.strftime("%Y-%m-%d %H:%M:%S")

        # Products
        products = []  # (id, name, cost, price)
        stock_left = {}
        for name, cat, cost, price, stock, low in PRODUCTS:
            cur = conn.execute(
                "INSERT INTO products (name, category, cost_price, sale_price, stock,"
                " low_stock_level, created_at) VALUES (?,?,?,?,?,?,?)",
                (name, cat, cost, price, stock, low, stamp),
            )
            pid = cur.lastrowid
            products.append((pid, name, cost, price))
            stock_left[pid] = stock
            conn.execute(
                "INSERT INTO stock_movements (product_id, change, reason, created_at)"
                " VALUES (?,?,?,?)",
                (pid, stock, "Opening stock", stamp),
            )

        # Customers
        customer_ids = []
        for name, phone, email, address in CUSTOMERS:
            cur = conn.execute(
                "INSERT INTO customers (name, phone, email, address, created_at)"
                " VALUES (?,?,?,?,?)",
                (name, phone, email, address, stamp),
            )
            customer_ids.append(cur.lastrowid)

        # Orders spread over the last 30 days (oldest first)
        planned = []
        for _ in range(45):
            days_ago = rng.randint(0, 29)
            when = now - timedelta(days=days_ago, hours=rng.randint(0, 9),
                                   minutes=rng.randint(0, 59))
            planned.append(when)
        planned.sort()

        for when in planned:
            days_ago = (now - when).days
            roll = rng.random()
            if days_ago > 3:
                status = ("Completed" if roll < 0.86
                          else "Cancelled" if roll < 0.93 else "Processing")
            else:
                status = ("Pending" if roll < 0.35
                          else "Processing" if roll < 0.6 else "Completed")

            customer_id = rng.choice(customer_ids + [None, None])
            chosen = rng.sample(products, rng.randint(1, 3))

            lines = []
            for pid, name, cost, price in chosen:
                qty = rng.randint(1, 4)
                if status != "Cancelled":
                    qty = min(qty, stock_left[pid])
                if qty <= 0:
                    continue
                lines.append((pid, name, qty, price, cost))
            if not lines:
                continue

            total = sum(q * p for _, _, q, p, _ in lines)
            cur = conn.execute(
                "INSERT INTO orders (customer_id, status, total, notes, created_at)"
                " VALUES (?,?,?,?,?)",
                (customer_id, status, total, "", when.strftime("%Y-%m-%d %H:%M:%S")),
            )
            order_id = cur.lastrowid
            for pid, name, qty, price, cost in lines:
                conn.execute(
                    "INSERT INTO order_items (order_id, product_id, product_name,"
                    " quantity, unit_price, unit_cost) VALUES (?,?,?,?,?,?)",
                    (order_id, pid, name, qty, price, cost),
                )
                if status != "Cancelled":
                    stock_left[pid] -= qty

        # Make two products low / out of stock so the alerts can be demonstrated
        by_name = {name: pid for pid, name, _, _ in products}
        stock_left[by_name["Embroidered Scarf"]] = 3
        stock_left[by_name["Earphones"]] = 0

        for pid, left in stock_left.items():
            conn.execute("UPDATE products SET stock=? WHERE id=?", (left, pid))

        # Expenses
        for title, category, amount, days_ago in EXPENSES:
            day = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d")
            conn.execute(
                "INSERT INTO expenses (title, category, amount, expense_date, notes)"
                " VALUES (?,?,?,?,?)",
                (title, category, amount, day, ""),
            )
    return True


# ==========================================================================
# BACKUP AND RESTORE
# ==========================================================================
# database/backup.py
# Download and restore a copy of the SQLite database.
#
# Why this matters: on Streamlit Community Cloud the app's files are NOT
# permanent. Download a backup often, and restore it after a restart.

def export_backup_bytes() -> bytes:
    """Return a consistent copy of the whole database as bytes."""
    init_db()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "backup.db"
        source = get_connection()
        copy = sqlite3.connect(target)
        try:
            source.backup(copy)
        finally:
            copy.close()
            source.close()
        return target.read_bytes()


def restore_backup_bytes(data: bytes) -> None:
    """Replace the current database with an uploaded backup (after checking it)."""
    with tempfile.TemporaryDirectory() as tmp:
        upload = Path(tmp) / "upload.db"
        upload.write_bytes(data)

        source = sqlite3.connect(upload)
        try:
            try:
                check = source.execute("PRAGMA integrity_check").fetchone()[0]
                tables = {
                    row[0]
                    for row in source.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
            except sqlite3.DatabaseError:
                raise ValueError("This file is not a valid ShopWise AI backup.")

            if check != "ok":
                raise ValueError("The backup file is damaged.")
            missing = REQUIRED_TABLES - tables
            if missing:
                raise ValueError(
                    "This is not a ShopWise AI backup. Missing tables: "
                    + ", ".join(sorted(missing))
                )

            init_db()
            destination = get_connection()
            try:
                source.backup(destination)
            finally:
                destination.close()
        finally:
            source.close()
    init_db()


# ==========================================================================
# 3. SERVICES (business logic)
# ==========================================================================
# All business logic (products, stock, customers, orders, finance, dashboard).
# Pages call these functions; these functions talk to the database in db.py.

# ==========================================================================
# INVENTORY
# ==========================================================================
# services/inventory_service.py
# Stock tracking. ALL stock changes in the app go through apply_stock_change(),
# so stock can never go below zero and every change is logged.

def stock_status(stock: int, low_level: int) -> str:
    if stock <= 0:
        return "Out of stock"
    if stock <= low_level:
        return "Low stock"
    return "In stock"


def apply_stock_change(conn, product_id: int, change: int, reason: str) -> int:
    """
    Change stock inside an already-open transaction.
    Raises ValueError if the product is missing or stock would go below zero.
    Returns the new stock number.
    """
    row = conn.execute(
        "SELECT name, stock FROM products WHERE id = ?", (product_id,)
    ).fetchone()
    if row is None:
        raise ValueError("Product not found.")

    new_stock = row["stock"] + change
    if new_stock < 0:
        raise ValueError(
            f"Not enough stock for '{row['name']}'. Available: {row['stock']}."
        )

    conn.execute("UPDATE products SET stock = ? WHERE id = ?", (new_stock, product_id))
    conn.execute(
        "INSERT INTO stock_movements (product_id, change, reason, created_at)"
        " VALUES (?,?,?,?)",
        (product_id, change, reason, now_str()),
    )
    return new_stock


def adjust_stock(product_id: int, change: int, reason: str = "") -> int:
    """Add (positive) or remove (negative) stock for one product."""
    if change == 0:
        raise ValueError("Quantity must not be zero.")
    reason = (reason or "").strip() or ("Stock added" if change > 0 else "Stock removed")
    with db_session(immediate=True) as conn:
        return apply_stock_change(conn, product_id, change, reason)


def get_low_stock() -> pd.DataFrame:
    """Products that are at or below their low-stock level."""
    df = read_df(
        "SELECT id, name, category, stock, low_stock_level FROM products"
        " WHERE stock <= low_stock_level ORDER BY stock ASC, name ASC"
    )
    df["status"] = [stock_status(s, l) for s, l in zip(df["stock"], df["low_stock_level"])]
    return df


def get_inventory_summary() -> dict:
    row = fetch_one(
        "SELECT COALESCE(SUM(stock),0) AS units,"
        " COALESCE(SUM(stock*cost_price),0) AS cost_value,"
        " COALESCE(SUM(stock*sale_price),0) AS retail_value,"
        " COALESCE(SUM(CASE WHEN stock <= 0 THEN 1 ELSE 0 END),0) AS out_of_stock,"
        " COALESCE(SUM(CASE WHEN stock > 0 AND stock <= low_stock_level THEN 1 ELSE 0 END),0)"
        "   AS low_stock,"
        " COUNT(*) AS products FROM products"
    )
    return row


def get_recent_movements(limit: int = 100) -> pd.DataFrame:
    return read_df(
        "SELECT m.created_at AS date, p.name AS product, m.change, m.reason"
        " FROM stock_movements m JOIN products p ON p.id = m.product_id"
        " ORDER BY m.id DESC LIMIT ?",
        (limit,),
    )


# ==========================================================================
# PRODUCTS
# ==========================================================================
# services/product_service.py
# Add, edit, delete and search products.

def _validate(name, category, cost_price, sale_price, low_stock_level):
    name = (name or "").strip()
    category = (category or "").strip() or "General"
    if not name:
        raise ValueError("Product name is required.")
    if cost_price < 0 or sale_price < 0:
        raise ValueError("Prices cannot be negative.")
    if low_stock_level < 0:
        raise ValueError("Low-stock level cannot be negative.")
    return name, category


def add_product(name, category, cost_price, sale_price, stock, low_stock_level) -> int:
    """Create a product. Returns its new id."""
    name, category = _validate(name, category, cost_price, sale_price, low_stock_level)
    if stock < 0:
        raise ValueError("Stock cannot be negative.")
    try:
        with db_session(immediate=True) as conn:
            cur = conn.execute(
                "INSERT INTO products (name, category, cost_price, sale_price, stock,"
                " low_stock_level, created_at) VALUES (?,?,?,?,0,?,?)",
                (name, category, float(cost_price), float(sale_price),
                 int(low_stock_level), now_str()),
            )
            product_id = cur.lastrowid
            if stock > 0:
                apply_stock_change(conn, product_id, int(stock), "Opening stock")
            return product_id
    except sqlite3.IntegrityError:
        raise ValueError("A product with this name already exists.")


def update_product(product_id, name, category, cost_price, sale_price, low_stock_level) -> None:
    """Edit product details. (Stock is changed on the Inventory page.)"""
    name, category = _validate(name, category, cost_price, sale_price, low_stock_level)
    try:
        with db_session() as conn:
            cur = conn.execute(
                "UPDATE products SET name=?, category=?, cost_price=?, sale_price=?,"
                " low_stock_level=? WHERE id=?",
                (name, category, float(cost_price), float(sale_price),
                 int(low_stock_level), product_id),
            )
            if cur.rowcount == 0:
                raise ValueError("Product not found.")
    except sqlite3.IntegrityError:
        raise ValueError("Another product already uses this name.")


def delete_product(product_id) -> None:
    """Delete a product. Old orders keep their history (name and prices)."""
    with db_session() as conn:
        cur = conn.execute("DELETE FROM products WHERE id=?", (product_id,))
        if cur.rowcount == 0:
            raise ValueError("Product not found.")


def get_product(product_id):
    return fetch_one("SELECT * FROM products WHERE id=?", (product_id,))


def get_categories() -> list:
    rows = fetch_all("SELECT DISTINCT category FROM products ORDER BY category")
    return [r["category"] for r in rows]


def list_products(search: str = "", category: str = "All") -> pd.DataFrame:
    """Return products as a table, with margin % and stock status columns."""
    sql = (
        "SELECT id, name, category, cost_price, sale_price, stock, low_stock_level"
        " FROM products WHERE 1=1"
    )
    params = []
    if search and search.strip():
        sql += " AND (name LIKE ? OR category LIKE ?)"
        like = f"%{search.strip()}%"
        params += [like, like]
    if category and category != "All":
        sql += " AND category = ?"
        params.append(category)
    sql += " ORDER BY name COLLATE NOCASE"

    df = read_df(sql, tuple(params))
    price = df["sale_price"].where(df["sale_price"] > 0)
    df["margin_pct"] = ((df["sale_price"] - df["cost_price"]) / price * 100).fillna(0).round(1)
    df["status"] = [stock_status(s, l) for s, l in zip(df["stock"], df["low_stock_level"])]
    return df


# ==========================================================================
# CUSTOMERS
# ==========================================================================
# services/customer_service.py
# Store and manage customer records.

def _clean(name, phone, email, address, notes):
    name = (name or "").strip()
    if not name:
        raise ValueError("Customer name is required.")
    return (name, (phone or "").strip(), (email or "").strip(),
            (address or "").strip(), (notes or "").strip())


def add_customer(name, phone="", email="", address="", notes="") -> int:
    name, phone, email, address, notes = _clean(name, phone, email, address, notes)
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO customers (name, phone, email, address, notes, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (name, phone, email, address, notes, now_str()),
        )
        return cur.lastrowid


def update_customer(customer_id, name, phone="", email="", address="", notes="") -> None:
    name, phone, email, address, notes = _clean(name, phone, email, address, notes)
    with db_session() as conn:
        cur = conn.execute(
            "UPDATE customers SET name=?, phone=?, email=?, address=?, notes=? WHERE id=?",
            (name, phone, email, address, notes, customer_id),
        )
        if cur.rowcount == 0:
            raise ValueError("Customer not found.")


def delete_customer(customer_id) -> None:
    """Delete a customer. Their old orders stay and show as 'Walk-in customer'."""
    with db_session() as conn:
        cur = conn.execute("DELETE FROM customers WHERE id=?", (customer_id,))
        if cur.rowcount == 0:
            raise ValueError("Customer not found.")


def get_customer(customer_id):
    return fetch_one("SELECT * FROM customers WHERE id=?", (customer_id,))


def get_customer_options() -> list:
    """List of (id, name) for dropdown menus."""
    rows = fetch_all("SELECT id, name FROM customers ORDER BY name COLLATE NOCASE")
    return [(r["id"], r["name"]) for r in rows]


def list_customers(search: str = "") -> pd.DataFrame:
    """Customers with number of orders and total money spent."""
    sql = (
        "SELECT c.id, c.name, c.phone, c.email, c.address,"
        " COUNT(o.id) AS orders, COALESCE(SUM(o.total),0) AS total_spent"
        " FROM customers c"
        " LEFT JOIN orders o ON o.customer_id = c.id AND o.status != 'Cancelled'"
        " WHERE 1=1"
    )
    params = []
    if search and search.strip():
        sql += " AND (c.name LIKE ? OR c.phone LIKE ? OR c.email LIKE ? OR c.address LIKE ?)"
        like = f"%{search.strip()}%"
        params += [like, like, like, like]
    sql += " GROUP BY c.id ORDER BY c.name COLLATE NOCASE"
    return read_df(sql, tuple(params))


def get_customer_orders(customer_id) -> pd.DataFrame:
    return read_df(
        "SELECT id, created_at AS date, status, total FROM orders"
        " WHERE customer_id = ? ORDER BY id DESC",
        (customer_id,),
    )


# ==========================================================================
# ORDERS
# ==========================================================================
# services/order_service.py
# Create orders, change their status and keep stock correct.
#
# SAFETY RULES (very important):
# 1. Creating an order, saving its items and reducing stock all happen in ONE
#    transaction. If any item has not enough stock, NOTHING is saved.
# 2. Cancelling an order puts the stock back. Re-opening it takes stock again
#    (and fails safely if the stock is no longer there).
# 3. Deleting an order that is not cancelled puts the stock back first.

def create_order(customer_id, items: list, notes: str = "", status: str = "Pending") -> int:
    """
    items = [{"product_id": 1, "quantity": 2}, ...]
    Returns the new order id. Raises ValueError with a friendly message.
    """
    if status not in config.ORDER_STATUSES or status == "Cancelled":
        raise ValueError("Please choose a valid status for a new order.")
    if not items:
        raise ValueError("Add at least one product to the order.")

    # Merge duplicate products (same product added twice)
    merged = {}
    for item in items:
        qty = int(item["quantity"])
        if qty <= 0:
            raise ValueError("Quantity must be at least 1.")
        pid = int(item["product_id"])
        merged[pid] = merged.get(pid, 0) + qty

    with db_session(immediate=True) as conn:
        cur = conn.execute(
            "INSERT INTO orders (customer_id, status, total, notes, created_at)"
            " VALUES (?,?,0,?,?)",
            (customer_id, status, (notes or "").strip(), now_str()),
        )
        order_id = cur.lastrowid
        total = 0.0

        for pid, qty in merged.items():
            product = conn.execute("SELECT * FROM products WHERE id=?", (pid,)).fetchone()
            if product is None:
                raise ValueError("One of the products no longer exists.")

            # Raises ValueError if stock is too low -> whole order is rolled back
            apply_stock_change(conn, pid, -qty, f"Order #{order_id}")

            conn.execute(
                "INSERT INTO order_items (order_id, product_id, product_name, quantity,"
                " unit_price, unit_cost) VALUES (?,?,?,?,?,?)",
                (order_id, pid, product["name"], qty,
                 product["sale_price"], product["cost_price"]),
            )
            total += qty * product["sale_price"]

        conn.execute("UPDATE orders SET total=? WHERE id=?", (total, order_id))
    return order_id


def update_status(order_id: int, new_status: str) -> None:
    """Change the status of an order and fix stock if needed."""
    if new_status not in config.ORDER_STATUSES:
        raise ValueError("Invalid status.")

    with db_session(immediate=True) as conn:
        order = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
        if order is None:
            raise ValueError("Order not found.")

        old_status = order["status"]
        if old_status == new_status:
            return

        items = conn.execute(
            "SELECT product_id, quantity FROM order_items WHERE order_id=?", (order_id,)
        ).fetchall()

        if new_status == "Cancelled" and old_status != "Cancelled":
            for item in items:
                if item["product_id"] is not None:
                    apply_stock_change(conn, item["product_id"], item["quantity"],
                                       f"Order #{order_id} cancelled")
        elif old_status == "Cancelled" and new_status != "Cancelled":
            for item in items:
                if item["product_id"] is not None:
                    apply_stock_change(conn, item["product_id"], -item["quantity"],
                                       f"Order #{order_id} re-opened")

        conn.execute("UPDATE orders SET status=? WHERE id=?", (new_status, order_id))


def delete_order(order_id: int) -> None:
    """Delete an order (its stock is returned if it was not cancelled)."""
    with db_session(immediate=True) as conn:
        order = conn.execute("SELECT * FROM orders WHERE id=?", (order_id,)).fetchone()
        if order is None:
            raise ValueError("Order not found.")

        if order["status"] != "Cancelled":
            items = conn.execute(
                "SELECT product_id, quantity FROM order_items WHERE order_id=?", (order_id,)
            ).fetchall()
            for item in items:
                if item["product_id"] is not None:
                    apply_stock_change(conn, item["product_id"], item["quantity"],
                                       f"Order #{order_id} deleted")
        conn.execute("DELETE FROM orders WHERE id=?", (order_id,))


def get_order(order_id: int):
    return fetch_one(
        "SELECT o.*, COALESCE(c.name,'Walk-in customer') AS customer"
        " FROM orders o LEFT JOIN customers c ON c.id = o.customer_id WHERE o.id=?",
        (order_id,),
    )


def get_order_items(order_id: int) -> pd.DataFrame:
    return read_df(
        "SELECT product_name AS product, quantity, unit_price,"
        " quantity * unit_price AS line_total"
        " FROM order_items WHERE order_id=? ORDER BY id",
        (order_id,),
    )


def list_orders(status: str = "All", search: str = "", limit: int = 500) -> pd.DataFrame:
    sql = (
        "SELECT o.id, COALESCE(c.name,'Walk-in customer') AS customer, o.status,"
        " o.total, o.created_at AS date,"
        " (SELECT COALESCE(SUM(quantity),0) FROM order_items WHERE order_id=o.id) AS items"
        " FROM orders o LEFT JOIN customers c ON c.id = o.customer_id WHERE 1=1"
    )
    params = []
    if status and status != "All":
        sql += " AND o.status = ?"
        params.append(status)
    if search and search.strip():
        sql += " AND (COALESCE(c.name,'Walk-in customer') LIKE ? OR CAST(o.id AS TEXT) LIKE ?)"
        like = f"%{search.strip()}%"
        params += [like, like]
    sql += " ORDER BY o.id DESC LIMIT ?"
    params.append(limit)
    return read_df(sql, tuple(params))


# ==========================================================================
# FINANCE
# ==========================================================================
# services/finance_service.py
# Sales, expenses and estimated profit.
#
# How the numbers are calculated:
#   Sales        = total of all orders that are NOT cancelled
#   Cost of goods = (cost price x quantity) of the items in those orders
#   Gross profit = Sales - Cost of goods
#   Net profit   = Gross profit - Expenses     (this is an ESTIMATE)

def get_summary(start: str, end: str) -> dict:
    sales = fetch_one(
        "SELECT COALESCE(SUM(total),0) AS sales, COUNT(*) AS orders FROM orders"
        " WHERE status != 'Cancelled' AND date(created_at) BETWEEN ? AND ?",
        (start, end),
    )
    cogs = fetch_one(
        "SELECT COALESCE(SUM(oi.quantity * oi.unit_cost),0) AS cogs"
        " FROM order_items oi JOIN orders o ON o.id = oi.order_id"
        " WHERE o.status != 'Cancelled' AND date(o.created_at) BETWEEN ? AND ?",
        (start, end),
    )
    exp = fetch_one(
        "SELECT COALESCE(SUM(amount),0) AS expenses FROM expenses"
        " WHERE expense_date BETWEEN ? AND ?",
        (start, end),
    )
    gross = sales["sales"] - cogs["cogs"]
    net = gross - exp["expenses"]
    margin = (net / sales["sales"] * 100) if sales["sales"] > 0 else 0.0
    return {
        "sales": sales["sales"],
        "orders": sales["orders"],
        "cogs": cogs["cogs"],
        "gross_profit": gross,
        "expenses": exp["expenses"],
        "net_profit": net,
        "margin_pct": margin,
    }


def first_activity_date() -> str:
    row = fetch_one(
        "SELECT MIN(d) AS first FROM ("
        " SELECT MIN(date(created_at)) AS d FROM orders"
        " UNION ALL SELECT MIN(expense_date) FROM expenses)"
    )
    return (row or {}).get("first") or today_str()


def daily_overview(start: str, end: str) -> pd.DataFrame:
    """One row per day: sales, cogs, expenses, profit."""
    start = max(start, first_activity_date())
    if start > end:
        start = end

    sales = read_df(
        "SELECT date(created_at) AS day, SUM(total) AS v FROM orders"
        " WHERE status != 'Cancelled' AND date(created_at) BETWEEN ? AND ? GROUP BY day",
        (start, end),
    )
    cogs = read_df(
        "SELECT date(o.created_at) AS day, SUM(oi.quantity * oi.unit_cost) AS v"
        " FROM order_items oi JOIN orders o ON o.id = oi.order_id"
        " WHERE o.status != 'Cancelled' AND date(o.created_at) BETWEEN ? AND ? GROUP BY day",
        (start, end),
    )
    exp = read_df(
        "SELECT expense_date AS day, SUM(amount) AS v FROM expenses"
        " WHERE expense_date BETWEEN ? AND ? GROUP BY day",
        (start, end),
    )

    days = pd.date_range(start, end).strftime("%Y-%m-%d")
    df = pd.DataFrame({"day": days})
    for col, source in (("sales", sales), ("cogs", cogs), ("expenses", exp)):
        lookup = dict(zip(source["day"], source["v"]))
        df[col] = [float(lookup.get(d, 0.0)) for d in df["day"]]
    df["profit"] = df["sales"] - df["cogs"] - df["expenses"]
    return df


def top_products(start: str, end: str, limit: int = 8) -> pd.DataFrame:
    return read_df(
        "SELECT oi.product_name AS product, SUM(oi.quantity) AS units,"
        " SUM(oi.quantity * oi.unit_price) AS revenue,"
        " SUM(oi.quantity * (oi.unit_price - oi.unit_cost)) AS profit"
        " FROM order_items oi JOIN orders o ON o.id = oi.order_id"
        " WHERE o.status != 'Cancelled' AND date(o.created_at) BETWEEN ? AND ?"
        " GROUP BY oi.product_name ORDER BY revenue DESC LIMIT ?",
        (start, end, limit),
    )


def expenses_by_category(start: str, end: str) -> pd.DataFrame:
    return read_df(
        "SELECT category, SUM(amount) AS amount FROM expenses"
        " WHERE expense_date BETWEEN ? AND ? GROUP BY category ORDER BY amount DESC",
        (start, end),
    )


def list_expenses(start: str, end: str) -> pd.DataFrame:
    return read_df(
        "SELECT id, expense_date AS date, title, category, amount, notes FROM expenses"
        " WHERE expense_date BETWEEN ? AND ? ORDER BY expense_date DESC, id DESC",
        (start, end),
    )


def add_expense(title, category, amount, expense_date, notes="") -> int:
    title = (title or "").strip()
    if not title:
        raise ValueError("Expense title is required.")
    if amount is None or amount <= 0:
        raise ValueError("Amount must be greater than zero.")
    if category not in config.EXPENSE_CATEGORIES:
        category = "Other"
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO expenses (title, category, amount, expense_date, notes)"
            " VALUES (?,?,?,?,?)",
            (title, category, float(amount), str(expense_date), (notes or "").strip()),
        )
        return cur.lastrowid


def delete_expense(expense_id: int) -> None:
    with db_session() as conn:
        cur = conn.execute("DELETE FROM expenses WHERE id=?", (expense_id,))
        if cur.rowcount == 0:
            raise ValueError("Expense not found.")


def sales_report(start: str, end: str) -> pd.DataFrame:
    """Order-level report for CSV download."""
    return read_df(
        "SELECT o.id AS order_id, o.created_at AS date,"
        " COALESCE(c.name,'Walk-in customer') AS customer, o.status, o.total, o.notes"
        " FROM orders o LEFT JOIN customers c ON c.id = o.customer_id"
        " WHERE date(o.created_at) BETWEEN ? AND ? ORDER BY o.id DESC",
        (start, end),
    )


# ==========================================================================
# DASHBOARD
# ==========================================================================
# services/dashboard_service.py
# Small counts and lists used on the Dashboard.

def get_counts() -> dict:
    return fetch_one(
        "SELECT"
        " (SELECT COUNT(*) FROM customers) AS customers,"
        " (SELECT COUNT(*) FROM products) AS products,"
        " (SELECT COUNT(*) FROM products WHERE stock <= low_stock_level) AS low_stock,"
        " (SELECT COUNT(*) FROM orders WHERE status = 'Pending') AS pending_orders,"
        " (SELECT COUNT(*) FROM orders) AS total_orders"
    )


def status_counts() -> pd.DataFrame:
    return read_df("SELECT status, COUNT(*) AS count FROM orders GROUP BY status")


def recent_orders(limit: int = 6) -> pd.DataFrame:
    return read_df(
        "SELECT o.id, COALESCE(c.name,'Walk-in customer') AS customer, o.status,"
        " o.total, o.created_at AS date"
        " FROM orders o LEFT JOIN customers c ON c.id = o.customer_id"
        " ORDER BY o.id DESC LIMIT ?",
        (limit,),
    )


# ==========================================================================
# 4. UI HELPERS, STYLES AND CHARTS
# ==========================================================================
# Look and feel: helper functions, CSS styles, dashboard cards and Plotly charts.

# ==========================================================================
# HELPERS (money, dates, tables, messages)
# ==========================================================================
# utils/helpers.py
# Small tools used by many pages: money format, date ranges, tables, messages.

PERIOD_OPTIONS = [
    "Today",
    "Last 7 days",
    "Last 30 days",
    "Last 90 days",
    "This month",
    "All time",
]


def money(value) -> str:
    """12500 -> 'Rs. 12,500'"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return f"{config.CURRENCY} {number:,.0f}"


def date_range_for(choice: str):
    """Turn a period name into (start_date, end_date) as 'YYYY-MM-DD' text."""
    today = date.today()
    if choice == "Today":
        start = today
    elif choice == "Last 7 days":
        start = today - timedelta(days=6)
    elif choice == "Last 30 days":
        start = today - timedelta(days=29)
    elif choice == "Last 90 days":
        start = today - timedelta(days=89)
    elif choice == "This month":
        start = today.replace(day=1)
    else:  # All time
        start = date(2000, 1, 1)
    return start.isoformat(), today.isoformat()


def format_money_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Return a copy of df where the given columns are shown as 'Rs. 1,234'."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = [money(v) for v in out[col]]
    return out


def show_table(df: pd.DataFrame, **kwargs) -> None:
    """Show a full-width table (works on old and new Streamlit versions)."""
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kwargs)
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True, **kwargs)


def show_chart(fig) -> None:
    """Show a full-width Plotly chart (works on old and new Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def flash(message: str, kind: str = "success") -> None:
    """Remember a message to show after the page reloads."""
    st.session_state["_flash"] = (kind, message)


def show_flash() -> None:
    """Show (and forget) the remembered message."""
    item = st.session_state.pop("_flash", None)
    if not item:
        return
    kind, message = item
    {"success": st.success, "error": st.error,
     "warning": st.warning, "info": st.info}.get(kind, st.info)(message)


# ==========================================================================
# STYLES (CSS, cards, headers)
# ==========================================================================
# utils/styles.py
# Look and feel: CSS, dashboard cards and page headers.

CARD_COLORS = {
    "teal": config.COLORS["primary"],
    "amber": config.COLORS["accent"],
    "blue": config.COLORS["blue"],
    "purple": config.COLORS["purple"],
    "red": config.COLORS["danger"],
    "green": config.COLORS["green"],
}

CSS = """
<style>
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }

.sw-header { margin-bottom: 0.6rem; }
.sw-header h1 { font-size: 1.9rem; margin: 0; color: #0F172A; font-weight: 700; }
.sw-header p  { margin: 2px 0 0 0; color: #64748B; font-size: 0.95rem; }

.sw-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 14px 18px; margin-bottom: 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06); border-left: 5px solid #0F766E;
}
.sw-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em;
            color: #64748B; font-weight: 600; }
.sw-value { font-size: 1.55rem; font-weight: 700; color: #0F172A; line-height: 1.25; }
.sw-hint  { font-size: 0.78rem; color: #64748B; }

.sw-brand { padding: 4px 0 10px 0; }
.sw-brand .name { font-size: 1.45rem; font-weight: 800; color: #0F766E; }
.sw-brand .tag  { font-size: 0.8rem; color: #64748B; }

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 7px 10px; border-radius: 10px; width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #E2E8F0; }

button[kind^="primary"], button[data-testid^="stBaseButton-primary"] { background: #0F766E; border-color: #0F766E; color: #fff; }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; }

@media (max-width: 640px) {
    .block-container { padding: 1rem 0.8rem 3rem 0.8rem; }
    .sw-header h1 { font-size: 1.5rem; }
    .sw-value { font-size: 1.3rem; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.markdown(
        f'<div class="sw-brand"><div class="name">{config.APP_ICON} {config.APP_NAME}</div>'
        f'<div class="tag">{config.APP_TAGLINE}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="sw-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, hint: str = "", tone: str = "teal") -> str:
    color = CARD_COLORS.get(tone, CARD_COLORS["teal"])
    return (
        f'<div class="sw-card" style="border-left-color:{color}">'
        f'<div class="sw-label">{label}</div>'
        f'<div class="sw-value">{value}</div>'
        f'<div class="sw-hint">{hint or "&nbsp;"}</div></div>'
    )


def metric_row(items: list) -> None:
    """items = [(label, value, hint, tone), ...]  (hint and tone are optional)"""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value = item[0], item[1]
        hint = item[2] if len(item) > 2 else ""
        tone = item[3] if len(item) > 3 else "teal"
        col.markdown(metric_card(label, value, hint, tone), unsafe_allow_html=True)


# ==========================================================================
# CHARTS (Plotly)
# ==========================================================================
# utils/charts.py
# All Plotly charts in one place so they share the same look.
# Every function returns a figure, or None when there is no data to draw.

C = config.COLORS
STATUS_COLORS = {
    "Pending": C["accent"],
    "Processing": C["blue"],
    "Completed": C["green"],
    "Cancelled": C["danger"],
}
PIE_COLORS = [C["primary"], C["accent"], C["blue"], C["purple"], C["danger"],
              C["green"], "#EC4899", C["muted"], "#0EA5E9"]


def _style(fig, height=330, unified=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", size=12, color="#0F172A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified" if unified else "closest",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False)
    return fig


def sales_trend(df):
    if df is None or df.empty or df["sales"].sum() == 0:
        return None
    fig = go.Figure(go.Scatter(
        x=df["day"], y=df["sales"], mode="lines+markers", name="Sales",
        line=dict(color=C["primary"], width=3), marker=dict(size=5),
        fill="tozeroy", fillcolor="rgba(15,118,110,0.12)",
        hovertemplate=f"{config.CURRENCY} %{{y:,.0f}}<extra></extra>",
    ))
    fig.update_yaxes(tickprefix=f"{config.CURRENCY} ")
    return _style(fig)


def profit_chart(df):
    if df is None or df.empty or (df["sales"].sum() == 0 and df["expenses"].sum() == 0):
        return None
    fig = go.Figure()
    fig.add_bar(x=df["day"], y=df["sales"], name="Sales", marker_color=C["primary"])
    fig.add_bar(x=df["day"], y=df["expenses"], name="Expenses", marker_color=C["accent"])
    fig.add_scatter(x=df["day"], y=df["profit"], name="Est. profit", mode="lines",
                    line=dict(color=C["purple"], width=3))
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickprefix=f"{config.CURRENCY} ")
    return _style(fig, height=360)


def top_products_chart(df, value="revenue"):
    if df is None or df.empty:
        return None
    data = df.sort_values(value, ascending=True)
    fig = go.Figure(go.Bar(
        x=data[value], y=data["product"], orientation="h",
        marker_color=C["primary"],
        hovertemplate=f"%{{y}}: {config.CURRENCY} %{{x:,.0f}}<extra></extra>",
    ))
    fig.update_xaxes(tickprefix=f"{config.CURRENCY} ")
    return _style(fig, height=max(260, 38 * len(data) + 60), unified=False)


def status_donut(df):
    if df is None or df.empty:
        return None
    colors = [STATUS_COLORS.get(s, C["muted"]) for s in df["status"]]
    fig = go.Figure(go.Pie(
        labels=df["status"], values=df["count"], hole=0.58,
        marker=dict(colors=colors), textinfo="value",
        hovertemplate="%{label}: %{value} orders<extra></extra>",
    ))
    fig.update_layout(showlegend=True)
    return _style(fig, height=300, unified=False)


def expense_donut(df):
    if df is None or df.empty:
        return None
    fig = go.Figure(go.Pie(
        labels=df["category"], values=df["amount"], hole=0.55,
        marker=dict(colors=PIE_COLORS[: len(df)]), textinfo="percent",
        hovertemplate=f"%{{label}}: {config.CURRENCY} %{{value:,.0f}}<extra></extra>",
    ))
    return _style(fig, height=320, unified=False)


# ==========================================================================
# 5. AI (Groq)
# ==========================================================================
# All AI code (Groq) in ONE file:
#   1. Groq connection (the only place that uses the API key)
#   2. Business assistant (smart tips + chat about your data)
#   3. Marketing assistant (English, Urdu, Roman Urdu)
# If AI is unavailable, the rest of the app keeps working.

# ==========================================================================
# GROQ CONNECTION
# ==========================================================================
# ai/groq_client.py
# The ONLY file that talks to Groq.
#
# Security: the API key is read from Streamlit Secrets (or an environment
# variable). It is never written in the code and never shown on screen.
# If the key is missing or Groq fails, the app keeps working: AI pages show a
# friendly message instead of crashing.

class AIUnavailableError(Exception):
    """Raised when AI cannot be used. The message is safe to show to users."""


def _secret(name: str):
    """Read one value from Streamlit secrets, or return None if not set."""
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def get_api_key():
    return _secret("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY") or None


def is_ai_available() -> bool:
    if not get_api_key():
        return False
    try:
        import groq  # noqa: F401
    except ImportError:
        return False
    return True


def chat(messages: list, temperature: float = 0.4, max_tokens: int = 900) -> str:
    """Send messages to Groq and return the reply text."""
    key = get_api_key()
    if not key:
        raise AIUnavailableError(
            "AI is not set up yet. Add GROQ_API_KEY to your Streamlit secrets."
        )
    try:
        from groq import Groq
    except ImportError:
        raise AIUnavailableError("The 'groq' package is not installed.")

    client = Groq(api_key=key, timeout=30.0, max_retries=1)
    models = [_secret("GROQ_MODEL") or config.GROQ_DEFAULT_MODEL, config.GROQ_FALLBACK_MODEL]

    last_problem = "unknown problem"
    for model in models:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text
            last_problem = "empty reply"
        except Exception as error:  # we never show the raw error (it could hold details)
            name = type(error).__name__
            if name == "AuthenticationError":
                raise AIUnavailableError("Groq rejected the API key. Please check it.")
            if name in ("NotFoundError", "BadRequestError", "PermissionDeniedError"):
                last_problem = f"model '{model}' not available"
                continue  # try the backup model
            if name == "RateLimitError":
                raise AIUnavailableError("Groq rate limit reached. Please wait a minute.")
            if name in ("APIConnectionError", "APITimeoutError"):
                raise AIUnavailableError("Could not reach Groq. Check your internet.")
            raise AIUnavailableError(f"The AI service had a problem ({name}).")

    raise AIUnavailableError(f"AI could not answer ({last_problem}).")


# ==========================================================================
# BUSINESS ASSISTANT
# ==========================================================================
# ai/business_assistant.py
# 1) rule_based_insights(): smart tips that need NO AI (always work).
# 2) ask(): sends your question + a summary of YOUR shop data to Groq.

SYSTEM_PROMPT = (
    "You are ShopWise AI, a friendly and practical business advisor for small shops "
    "and home-based businesses in Pakistan. Use ONLY the shop data provided for numbers "
    "and never invent figures. If the data is not enough, say so. Give short, clear, "
    "actionable advice (use bullet points). Answer in the same language the owner "
    "writes in (English, Urdu or Roman Urdu). Currency is Pakistani Rupees (Rs.)."
)


def _periods():
    today = date.today()
    last7 = ((today - timedelta(days=6)).isoformat(), today.isoformat())
    prev7 = ((today - timedelta(days=13)).isoformat(), (today - timedelta(days=7)).isoformat())
    last30 = ((today - timedelta(days=29)).isoformat(), today.isoformat())
    return last7, prev7, last30


def rule_based_insights() -> list:
    """Simple data-based tips. No internet or AI needed."""
    tips = []
    counts = get_counts()
    if counts["products"] == 0:
        return ["Add your first products to start getting insights."]

    last7, prev7, last30 = _periods()
    s7 = get_summary(*last7)
    p7 = get_summary(*prev7)
    s30 = get_summary(*last30)

    if s30["orders"] == 0:
        tips.append("📉 No sales in the last 30 days. Try a promotion from the "
                    "**AI Marketing** page to bring customers in.")
    else:
        if p7["sales"] > 0:
            change = (s7["sales"] - p7["sales"]) / p7["sales"] * 100
            if change >= 5:
                tips.append(f"📈 Sales are **up {change:.0f}%** compared with the week before. Keep it up!")
            elif change <= -5:
                tips.append(f"📉 Sales are **down {abs(change):.0f}%** compared with the week before. "
                            "Consider a small discount or a WhatsApp promotion.")
        if s30["net_profit"] < 0:
            tips.append(f"⚠️ Your estimated profit over 30 days is **negative** "
                        f"({money(s30['net_profit'])}). Review your expenses.")
        elif s30["sales"] > 0:
            tips.append(f"💰 Estimated profit in the last 30 days: **{money(s30['net_profit'])}** "
                        f"({s30['margin_pct']:.0f}% of sales).")
        if s30["sales"] > 0 and s30["expenses"] / s30["sales"] > 0.4:
            tips.append("🧾 Expenses are more than 40% of your sales. Look for costs you can reduce.")

        top = top_products(*last30, limit=1)
        if not top.empty:
            tips.append(f"⭐ Best seller (30 days): **{top.iloc[0]['product']}** "
                        f"({int(top.iloc[0]['units'])} sold). Make sure it never runs out.")

    low = get_low_stock()
    if not low.empty:
        out = low[low["stock"] <= 0]["name"].tolist()
        few = low[low["stock"] > 0]["name"].tolist()
        if out:
            tips.append("🚫 Out of stock: **" + ", ".join(out[:5]) + "**. Restock to avoid lost sales.")
        if few:
            tips.append("🔔 Running low: **" + ", ".join(few[:5]) + "**.")

    if counts["pending_orders"] > 0:
        tips.append(f"⏳ You have **{counts['pending_orders']} pending order(s)**. "
                    "Update their status so customers are not kept waiting.")

    products = list_products()
    thin = products[(products["margin_pct"] < 10) & (products["sale_price"] > 0)]
    if not thin.empty:
        tips.append("🏷️ Very low profit margin (under 10%): **"
                    + ", ".join(thin["name"].head(4)) + "**. Consider raising the price.")

    return tips or ["Everything looks healthy. Keep recording sales and expenses."]


def build_context() -> str:
    """A short text summary of the shop that is sent to the AI."""
    last7, _, last30 = _periods()
    s7 = get_summary(*last7)
    s30 = get_summary(*last30)
    counts = get_counts()
    low = get_low_stock()
    top = top_products(*last30, limit=5)
    exp = expenses_by_category(*last30)
    products = list_products()

    lines = [
        "SHOP DATA (today is " + date.today().isoformat() + ")",
        f"Products: {counts['products']}, Customers: {counts['customers']}, "
        f"Total orders: {counts['total_orders']}, Pending orders: {counts['pending_orders']}",
        f"Last 7 days: sales {money(s7['sales'])}, orders {s7['orders']}, "
        f"est. profit {money(s7['net_profit'])}",
        f"Last 30 days: sales {money(s30['sales'])}, orders {s30['orders']}, "
        f"cost of goods {money(s30['cogs'])}, expenses {money(s30['expenses'])}, "
        f"est. profit {money(s30['net_profit'])}",
    ]
    if not top.empty:
        lines.append("Top products (30 days): " + "; ".join(
            f"{r.product} ({int(r.units)} units, profit {money(r.profit)})" for r in top.itertuples()))
    if not exp.empty:
        lines.append("Expenses by category (30 days): " + "; ".join(
            f"{r.category} {money(r.amount)}" for r in exp.itertuples()))
    if not low.empty:
        lines.append("Low/out of stock: " + "; ".join(
            f"{r.name} ({r.stock} left)" for r in low.head(10).itertuples()))
    if not products.empty:
        lines.append("Product prices: " + "; ".join(
            f"{r.name} cost {money(r.cost_price)} / price {money(r.sale_price)}"
            for r in products.head(25).itertuples()))
    return "\n".join(lines)


def ask(question: str, history: list = None) -> str:
    """Ask Groq a question about the shop. Raises AIUnavailableError on problems."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + build_context()},
    ]
    for item in (history or [])[-6:]:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": question})
    return chat(messages, temperature=0.3, max_tokens=800)


# ==========================================================================
# MARKETING ASSISTANT
# ==========================================================================
# ai/marketing_assistant.py
# Generates marketing content in English, Urdu and Roman Urdu.
# If AI is not available, a simple built-in template is used instead.

LANGUAGES = ["English", "Urdu", "Roman Urdu"]

CONTENT_TYPES = [
    "Social media caption",
    "Product description",
    "WhatsApp promotion message",
    "Discount / offer announcement",
    "Festival greeting with offer",
]

TONES = ["Friendly", "Professional", "Exciting", "Luxury", "Simple and short"]

LANGUAGE_RULES = {
    "English": "Write in clear, natural English.",
    "Urdu": "Write ONLY in Urdu script (اردو). Do not use English letters except for "
            "brand/product names and the currency Rs.",
    "Roman Urdu": "Write in Roman Urdu: Urdu language written with English letters "
                  "(for example: 'Aaj hi order karein'). Do NOT use Urdu script.",
}


def generate(product: str, price, content_type: str, language: str, tone: str,
             details: str = "", hashtags: bool = True):
    """
    Returns (text, used_ai, note).
    Falls back to a simple template if AI is missing or fails.
    """
    prompt = (
        f"Create a '{content_type}' for a small shop.\n"
        f"Product: {product}\n"
        + (f"Price: {money(price)}\n" if price else "")
        + (f"Extra details / offer: {details.strip()}\n" if details and details.strip() else "")
        + f"Tone: {tone}\n"
        f"Language: {language}. {LANGUAGE_RULES[language]}\n"
        + ("Add 4 to 6 relevant hashtags at the end.\n" if hashtags else "Do not add hashtags.\n")
        + "Use a few fitting emojis. Keep it short and ready to copy-paste. "
          "Return ONLY the final text, with no explanation."
    )
    messages = [
        {"role": "system",
         "content": "You are an expert marketing copywriter for small businesses in Pakistan."},
        {"role": "user", "content": prompt},
    ]

    if not is_ai_available():
        return (fallback_text(product, price, language, details), False,
                "AI is not set up, so a simple template was used. Add your Groq key for custom content.")
    try:
        return chat(messages, temperature=0.8, max_tokens=700), True, ""
    except AIUnavailableError as error:
        return (fallback_text(product, price, language, details), False,
                f"{error} A simple template was used instead.")


def fallback_text(product: str, price, language: str, details: str = "") -> str:
    """A basic ready-made message used when AI is not available."""
    offer = (details or "").strip()
    price_part = money(price) if price else ""

    if language == "Urdu":
        price_text = f" صرف {price_part} میں" if price_part else ""
        return (f"✨ {product} اب دستیاب ہے{price_text}! {offer}\n"
                "آج ہی ہم سے رابطہ کریں یا دکان پر تشریف لائیں۔ اسٹاک محدود ہے! 🛍️").replace("  ", " ")
    if language == "Roman Urdu":
        price_text = f" sirf {price_part} mein" if price_part else ""
        return (f"✨ {product} ab dastiyab hai{price_text}! {offer}\n"
                "Aaj hi humse rabta karein ya dukaan par tashreef layein. Stock limited hai! 🛍️").replace("  ", " ")
    price_text = f" for only {price_part}" if price_part else ""
    return (f"✨ {product} is now available{price_text}! {offer}\n"
            "Visit us or message us to order today. Limited stock, don't miss out! 🛍️").replace("  ", " ")


# ==========================================================================
# 6. PAGES (the 8 screens)
# ==========================================================================
# All 8 screens of the app. Each render_...() function draws one page.

# ==========================================================================
# DASHBOARD
# ==========================================================================
# views/dashboard.py
# Overview: sales, orders, customers, products and profit.

def render_dashboard() -> None:
    page_header("Dashboard", "Your shop at a glance")
    show_flash()

    period = st.selectbox("Period", PERIOD_OPTIONS, index=2, key="dash_period")
    start, end = date_range_for(period)

    summary = get_summary(start, end)
    counts = get_counts()

    metric_row([
        ("Sales", money(summary["sales"]), f"{summary['orders']} order(s) in this period", "teal"),
        ("Estimated profit", money(summary["net_profit"]),
         f"{summary['margin_pct']:.0f}% of sales", "green" if summary["net_profit"] >= 0 else "red"),
        ("Expenses", money(summary["expenses"]), "Rent, bills, salaries...", "amber"),
    ])
    metric_row([
        ("Customers", f"{counts['customers']:,}", "Saved customers", "blue"),
        ("Products", f"{counts['products']:,}", "In your catalogue", "purple"),
        ("Pending orders", f"{counts['pending_orders']:,}", "Waiting for action", "amber"),
        ("Low stock", f"{counts['low_stock']:,}", "Need restocking",
         "red" if counts["low_stock"] else "green"),
    ])

    if counts["low_stock"]:
        st.warning(f"⚠️ {counts['low_stock']} product(s) are low or out of stock. "
                   "Open **Inventory** to see them.")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Sales trend")
        fig = sales_trend(daily_overview(start, end))
        if fig:
            show_chart(fig)
        else:
            st.info("No sales in this period yet.")
    with right:
        st.subheader("Orders by status")
        fig = status_donut(status_counts())
        if fig:
            show_chart(fig)
        else:
            st.info("No orders yet.")

    left, right = st.columns(2)
    with left:
        st.subheader("Top products")
        top = top_products(start, end)
        fig = top_products_chart(top)
        if fig:
            show_chart(fig)
        else:
            st.info("No product sales in this period.")
    with right:
        st.subheader("Recent orders")
        recent = recent_orders()
        if recent.empty:
            st.info("No orders yet. Create one on the **Orders** page.")
        else:
            recent = format_money_columns(recent, ["total"])
            recent.columns = ["Order #", "Customer", "Status", "Total", "Date"]
            show_table(recent)


# ==========================================================================
# PRODUCT MANAGEMENT
# ==========================================================================
# views/products.py
# Add, edit, delete and search products.

def render_products() -> None:
    page_header("Products", "Add, edit, delete and search your products")
    show_flash()
    tab_list, tab_add, tab_edit = st.tabs(["📋 All products", "➕ Add product", "✏️ Edit / Delete"])
    with tab_list:
        _products_list_tab()
    with tab_add:
        _products_add_tab()
    with tab_edit:
        _products_edit_tab()


def _products_list_tab() -> None:
    col1, col2 = st.columns([2, 1])
    search = col1.text_input("Search", placeholder="Type a product name or category...",
                             key="prod_search")
    category = col2.selectbox("Category", ["All"] + get_categories(),
                              key="prod_category")
    df = list_products(search, category)
    if df.empty:
        st.info("No products found. Use the **Add product** tab to create one.")
        return

    st.caption(f"{len(df)} product(s)")
    view = df[["name", "category", "cost_price", "sale_price", "margin_pct", "stock", "status"]]
    view = format_money_columns(view, ["cost_price", "sale_price"])
    view.columns = ["Product", "Category", "Cost", "Price", "Margin %", "Stock", "Status"]
    show_table(view)


def _products_add_tab() -> None:
    existing = get_categories()
    if existing:
        st.caption("Existing categories: " + ", ".join(existing))

    with st.form("add_product_form", clear_on_submit=True):
        name = st.text_input("Product name *")
        category = st.text_input("Category", placeholder="e.g. Grocery, Clothes, Electronics")
        col1, col2 = st.columns(2)
        cost = col1.number_input("Cost price (Rs.)", min_value=0.0, step=10.0, value=0.0)
        price = col2.number_input("Sale price (Rs.)", min_value=0.0, step=10.0, value=0.0)
        col3, col4 = st.columns(2)
        stock = col3.number_input("Opening stock", min_value=0, step=1, value=0)
        low = col4.number_input("Low-stock alert level", min_value=0, step=1, value=5,
                                help="You get an alert when stock falls to this number or below.")
        submitted = st.form_submit_button("Save product", type="primary")

    if submitted:
        try:
            add_product(name, category, cost, price, int(stock), int(low))
        except ValueError as error:
            st.error(str(error))
        else:
            if price < cost:
                flash(f"'{name.strip()}' was added, but its sale price is lower than its cost price.",
                      "warning")
            else:
                flash(f"✅ '{name.strip()}' was added.")
            st.rerun()


def _products_edit_tab() -> None:
    df = list_products()
    if df.empty:
        st.info("No products yet.")
        return

    labels = {int(r["id"]): f"{r['name']}  ({r['category']})" for r in df.to_dict("records")}
    product_id = st.selectbox("Choose a product", list(labels.keys()),
                              format_func=lambda i: labels[i], key="prod_edit_select")
    product = get_product(product_id)
    if product is None:
        st.warning("That product no longer exists.")
        return

    st.caption(f"Current stock: **{product['stock']}** (change stock on the Inventory page)")

    with st.form(f"edit_product_form_{product_id}"):
        name = st.text_input("Product name *", value=product["name"])
        category = st.text_input("Category", value=product["category"])
        col1, col2 = st.columns(2)
        cost = col1.number_input("Cost price (Rs.)", min_value=0.0, step=10.0,
                                 value=float(product["cost_price"]))
        price = col2.number_input("Sale price (Rs.)", min_value=0.0, step=10.0,
                                  value=float(product["sale_price"]))
        low = st.number_input("Low-stock alert level", min_value=0, step=1,
                              value=int(product["low_stock_level"]))
        saved = st.form_submit_button("Update product", type="primary")

    if saved:
        try:
            update_product(product_id, name, category, cost, price, int(low))
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"✅ '{name.strip()}' was updated.")
            st.rerun()

    st.divider()
    st.markdown("**Delete this product**")
    st.caption("Old orders keep their history even if the product is deleted.")
    confirm = st.checkbox(f"Yes, delete '{product['name']}'", key=f"del_prod_{product_id}")
    if st.button("🗑️ Delete product", key=f"del_prod_btn_{product_id}", disabled=not confirm):
        try:
            delete_product(product_id)
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"🗑️ '{product['name']}' was deleted.")
            st.rerun()


# ==========================================================================
# INVENTORY MANAGEMENT
# ==========================================================================
# views/inventory.py
# Stock levels, low-stock alerts and stock adjustments.

def render_inventory() -> None:
    page_header("Inventory", "Track stock and get low-stock alerts")
    show_flash()

    summary = get_inventory_summary()
    metric_row([
        ("Units in stock", f"{summary['units']:,}", f"{summary['products']} product(s)", "teal"),
        ("Stock value (cost)", money(summary["cost_value"]), "What your stock cost you", "blue"),
        ("Stock value (retail)", money(summary["retail_value"]), "If all sold at full price", "green"),
        ("Needs attention", f"{summary['low_stock'] + summary['out_of_stock']}",
         f"{summary['out_of_stock']} out of stock, {summary['low_stock']} low",
         "red" if (summary["low_stock"] + summary["out_of_stock"]) else "green"),
    ])

    low = get_low_stock()
    if not low.empty:
        st.warning(f"⚠️ {len(low)} product(s) need restocking.")
        with st.expander("See low-stock products", expanded=True):
            view = low[["name", "category", "stock", "low_stock_level", "status"]].copy()
            view.columns = ["Product", "Category", "Stock", "Alert level", "Status"]
            show_table(view)

    tab_levels, tab_adjust, tab_history = st.tabs(["📦 Stock levels", "🔧 Adjust stock", "🕘 History"])

    with tab_levels:
        only_low = st.toggle("Show only low / out-of-stock products", key="inv_only_low")
        df = list_products()
        if only_low:
            df = df[df["status"] != "In stock"]
        if df.empty:
            st.info("Nothing to show.")
        else:
            view = df[["name", "category", "stock", "low_stock_level", "status"]].copy()
            view.columns = ["Product", "Category", "Stock", "Alert level", "Status"]
            show_table(view)

    with tab_adjust:
        _inventory_adjust_tab()

    with tab_history:
        history = get_recent_movements()
        if history.empty:
            st.info("No stock movements yet.")
        else:
            history.columns = ["Date", "Product", "Change", "Reason"]
            show_table(history)


def _inventory_adjust_tab() -> None:
    df = list_products()
    if df.empty:
        st.info("Add products first.")
        return

    labels = {int(r["id"]): f"{r['name']}  (stock: {r['stock']})" for r in df.to_dict("records")}
    with st.form("adjust_stock_form", clear_on_submit=True):
        product_id = st.selectbox("Product", list(labels.keys()), format_func=lambda i: labels[i])
        action = st.radio("What happened?",
                          ["Add stock (new delivery)", "Remove stock (damaged, lost, correction)"],
                          horizontal=True)
        quantity = st.number_input("Quantity", min_value=1, step=1, value=1)
        reason = st.text_input("Reason (optional)", placeholder="e.g. New delivery from supplier")
        submitted = st.form_submit_button("Update stock", type="primary")

    if submitted:
        change = int(quantity) if action.startswith("Add") else -int(quantity)
        try:
            new_stock = adjust_stock(product_id, change, reason)
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"✅ Stock updated. New stock: {new_stock}.")
            st.rerun()


# ==========================================================================
# ORDER MANAGEMENT
# ==========================================================================
# views/orders.py
# Create orders, manage statuses. Stock is updated safely by order_service.

def render_orders() -> None:
    page_header("Orders", "Create orders and track their status")
    show_flash()
    tab_new, tab_all = st.tabs(["🛒 New order", "📑 All orders"])
    with tab_new:
        _orders_new_order_tab()
    with tab_all:
        _orders_all_orders_tab()


# --------------------------------------------------------------------------
# New order (with a shopping cart kept in session_state)
# --------------------------------------------------------------------------
def _orders_new_order_tab() -> None:
    cart = st.session_state.setdefault("cart", [])

    customers = {None: "Walk-in customer"}
    customers.update(dict(get_customer_options()))
    customer_id = st.selectbox("Customer", list(customers.keys()),
                               format_func=lambda k: customers[k], key="order_customer")

    products = list_products()
    available = products[products["stock"] > 0]
    if available.empty:
        st.warning("No products in stock. Add products or restock first.")
        return

    pmap = {int(r["id"]): r for r in available.to_dict("records")}

    col1, col2, col3 = st.columns([3, 1, 1])
    product_id = col1.selectbox(
        "Product", list(pmap.keys()), key="order_product",
        format_func=lambda i: f"{pmap[i]['name']} - {money(pmap[i]['sale_price'])} "
                              f"(stock {pmap[i]['stock']})")
    quantity = col2.number_input("Qty", min_value=1, step=1, value=1, key="order_qty")
    col3.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
    if col3.button("➕ Add", key="order_add_btn"):
        product = pmap[product_id]
        existing = next((i for i in cart if i["product_id"] == product_id), None)
        wanted = int(quantity) + (existing["quantity"] if existing else 0)
        if wanted > product["stock"]:
            st.error(f"Only {product['stock']} of '{product['name']}' in stock.")
        elif existing:
            existing["quantity"] = wanted
        else:
            cart.append({"product_id": product_id, "name": product["name"],
                         "price": float(product["sale_price"]), "quantity": int(quantity)})

    st.markdown("#### Cart")
    if not cart:
        st.info("Your cart is empty. Choose a product and press **Add**.")
        return

    for index, item in enumerate(cart):
        c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
        c1.write(f"**{item['name']}**")
        c2.write(f"{item['quantity']} × {money(item['price'])}")
        c3.write(money(item["quantity"] * item["price"]))
        if c4.button("✖", key=f"cart_remove_{index}", help="Remove this item"):
            cart.pop(index)
            st.rerun()

    total = sum(i["quantity"] * i["price"] for i in cart)
    st.markdown(f"### Total: {money(total)}")

    col_a, col_b = st.columns(2)
    status = col_a.selectbox("Order status", [s for s in config.ORDER_STATUSES if s != "Cancelled"],
                             key="order_status")
    notes = col_b.text_input("Notes (optional)", key="order_notes")

    place, clear = st.columns(2)
    if clear.button("Clear cart", key="cart_clear"):
        st.session_state["cart"] = []
        st.rerun()
    if place.button("✅ Place order", type="primary", key="cart_place"):
        try:
            order_id = create_order(
                customer_id,
                [{"product_id": i["product_id"], "quantity": i["quantity"]} for i in cart],
                notes, status)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["cart"] = []
            flash(f"✅ Order #{order_id} was created and stock was updated.")
            st.rerun()


# --------------------------------------------------------------------------
# All orders
# --------------------------------------------------------------------------
def _orders_all_orders_tab() -> None:
    col1, col2 = st.columns([1, 2])
    status_filter = col1.selectbox("Status", ["All"] + config.ORDER_STATUSES, key="orders_status")
    search = col2.text_input("Search", placeholder="Customer name or order number...",
                             key="orders_search")

    df = list_orders(status_filter, search)
    if df.empty:
        st.info("No orders found.")
        return

    st.caption(f"{len(df)} order(s)")
    view = format_money_columns(df, ["total"])
    view = view[["id", "date", "customer", "items", "total", "status"]]
    view.columns = ["Order #", "Date", "Customer", "Items", "Total", "Status"]
    show_table(view)

    st.divider()
    st.markdown("#### Manage an order")
    labels = {int(r["id"]): f"#{r['id']} - {r['customer']} - {r['status']} - {money(r['total'])}"
              for r in df.to_dict("records")}
    order_id = st.selectbox("Choose an order", list(labels.keys()),
                            format_func=lambda i: labels[i], key="orders_manage")
    order = get_order(order_id)
    if order is None:
        st.warning("That order no longer exists.")
        return

    st.write(f"**Customer:** {order['customer']}  |  **Date:** {order['created_at']}")
    if order["notes"]:
        st.write(f"**Notes:** {order['notes']}")
    items = format_money_columns(get_order_items(order_id), ["unit_price", "line_total"])
    items.columns = ["Product", "Qty", "Price", "Line total"]
    show_table(items)
    st.write(f"**Order total: {money(order['total'])}**")

    new_status = st.selectbox("Change status", config.ORDER_STATUSES,
                              index=config.ORDER_STATUSES.index(order["status"]),
                              key=f"order_new_status_{order_id}")
    if st.button("Update status", key=f"order_update_{order_id}", type="primary"):
        try:
            update_status(order_id, new_status)
        except ValueError as error:
            st.error(str(error))
        else:
            note = ""
            if new_status == "Cancelled" and order["status"] != "Cancelled":
                note = " Stock was returned."
            flash(f"✅ Order #{order_id} is now '{new_status}'.{note}")
            st.rerun()

    with st.expander("Delete this order"):
        st.caption("If the order is not cancelled, its stock is returned.")
        confirm = st.checkbox(f"Yes, delete order #{order_id}", key=f"order_del_{order_id}")
        if st.button("🗑️ Delete order", key=f"order_del_btn_{order_id}", disabled=not confirm):
            try:
                delete_order(order_id)
            except ValueError as error:
                st.error(str(error))
            else:
                flash(f"🗑️ Order #{order_id} was deleted.")
                st.rerun()


# ==========================================================================
# CUSTOMER MANAGEMENT
# ==========================================================================
# views/customers.py
# Store and manage customer records.

def render_customers() -> None:
    page_header("Customers", "Keep your customer records in one place")
    show_flash()
    tab_list, tab_add, tab_edit = st.tabs(["👥 All customers", "➕ Add customer", "✏️ Edit / Delete"])
    with tab_list:
        _customers_list_tab()
    with tab_add:
        _customers_add_tab()
    with tab_edit:
        _customers_edit_tab()


def _customers_list_tab() -> None:
    search = st.text_input("Search", placeholder="Name, phone, email or address...",
                           key="cust_search")
    df = list_customers(search)
    if df.empty:
        st.info("No customers found.")
        return
    st.caption(f"{len(df)} customer(s)")
    view = format_money_columns(df, ["total_spent"])
    view = view[["name", "phone", "email", "address", "orders", "total_spent"]]
    view.columns = ["Name", "Phone", "Email", "Address", "Orders", "Total spent"]
    show_table(view)


def _customers_add_tab() -> None:
    with st.form("add_customer_form", clear_on_submit=True):
        name = st.text_input("Full name *")
        col1, col2 = st.columns(2)
        phone = col1.text_input("Phone")
        email = col2.text_input("Email")
        address = st.text_input("Address")
        notes = st.text_area("Notes", height=80)
        submitted = st.form_submit_button("Save customer", type="primary")

    if submitted:
        try:
            add_customer(name, phone, email, address, notes)
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"✅ Customer '{name.strip()}' was added.")
            st.rerun()


def _customers_edit_tab() -> None:
    options = get_customer_options()
    if not options:
        st.info("No customers yet.")
        return

    labels = dict(options)
    customer_id = st.selectbox("Choose a customer", list(labels.keys()),
                               format_func=lambda i: labels[i], key="cust_edit_select")
    customer = get_customer(customer_id)
    if customer is None:
        st.warning("That customer no longer exists.")
        return

    with st.form(f"edit_customer_form_{customer_id}"):
        name = st.text_input("Full name *", value=customer["name"])
        col1, col2 = st.columns(2)
        phone = col1.text_input("Phone", value=customer["phone"] or "")
        email = col2.text_input("Email", value=customer["email"] or "")
        address = st.text_input("Address", value=customer["address"] or "")
        notes = st.text_area("Notes", value=customer["notes"] or "", height=80)
        saved = st.form_submit_button("Update customer", type="primary")

    if saved:
        try:
            update_customer(customer_id, name, phone, email, address, notes)
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"✅ Customer '{name.strip()}' was updated.")
            st.rerun()

    st.markdown("**Order history**")
    history = get_customer_orders(customer_id)
    if history.empty:
        st.caption("This customer has no orders yet.")
    else:
        history = format_money_columns(history, ["total"])
        history.columns = ["Order #", "Date", "Status", "Total"]
        show_table(history)

    st.divider()
    st.markdown("**Delete this customer**")
    st.caption("Their old orders are kept and shown as 'Walk-in customer'.")
    confirm = st.checkbox(f"Yes, delete '{customer['name']}'", key=f"del_cust_{customer_id}")
    if st.button("🗑️ Delete customer", key=f"del_cust_btn_{customer_id}", disabled=not confirm):
        try:
            delete_customer(customer_id)
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"🗑️ '{customer['name']}' was deleted.")
            st.rerun()


# ==========================================================================
# FINANCE AND REPORTS
# ==========================================================================
# views/finance.py
# Sales, expenses, estimated profit and downloadable reports.

def _csv(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")  # utf-8-sig opens nicely in Excel


def render_finance() -> None:
    page_header("Finance & Reports", "Track sales, expenses and estimated profit")
    show_flash()

    choice = st.selectbox("Period", PERIOD_OPTIONS + ["Custom range"], index=2, key="fin_period")
    if choice == "Custom range":
        col1, col2 = st.columns(2)
        from_date = col1.date_input("From", value=date.today() - timedelta(days=30), key="fin_from")
        to_date = col2.date_input("To", value=date.today(), key="fin_to")
        if from_date > to_date:
            st.error("The 'From' date must be before the 'To' date.")
            return
        start, end = from_date.isoformat(), to_date.isoformat()
    else:
        start, end = date_range_for(choice)

    tab_overview, tab_expenses, tab_reports = st.tabs(["📈 Overview", "🧾 Expenses", "⬇️ Download reports"])
    with tab_overview:
        _finance_overview_tab(start, end)
    with tab_expenses:
        _finance_expenses_tab(start, end)
    with tab_reports:
        _finance_reports_tab(start, end)


def _finance_overview_tab(start: str, end: str) -> None:
    s = get_summary(start, end)
    metric_row([
        ("Sales", money(s["sales"]), f"{s['orders']} order(s)", "teal"),
        ("Cost of goods", money(s["cogs"]), "What the sold items cost you", "blue"),
        ("Gross profit", money(s["gross_profit"]), "Sales - cost of goods",
         "green" if s["gross_profit"] >= 0 else "red"),
    ])
    metric_row([
        ("Expenses", money(s["expenses"]), "Rent, bills, salaries...", "amber"),
        ("Estimated net profit", money(s["net_profit"]), "Gross profit - expenses",
         "green" if s["net_profit"] >= 0 else "red"),
        ("Profit margin", f"{s['margin_pct']:.1f}%", "Net profit / sales", "purple"),
    ])
    st.caption("Sales include all orders that are not cancelled. Profit is an estimate "
               "based on the cost prices saved when each order was created.")

    st.subheader("Sales, expenses and profit by day")
    daily = daily_overview(start, end)
    fig = profit_chart(daily)
    if fig:
        show_chart(fig)
    else:
        st.info("No sales or expenses in this period.")

    left, right = st.columns(2)
    with left:
        st.subheader("Expenses by category")
        fig = expense_donut(expenses_by_category(start, end))
        if fig:
            show_chart(fig)
        else:
            st.info("No expenses in this period.")
    with right:
        st.subheader("Best-selling products")
        top = top_products(start, end)
        fig = top_products_chart(top)
        if fig:
            show_chart(fig)
        else:
            st.info("No product sales in this period.")

    if not top.empty:
        view = format_money_columns(top, ["revenue", "profit"])
        view.columns = ["Product", "Units sold", "Revenue", "Profit"]
        show_table(view)


def _finance_expenses_tab(start: str, end: str) -> None:
    st.markdown("#### Add an expense")
    with st.form("add_expense_form", clear_on_submit=True):
        title = st.text_input("What was it for? *", placeholder="e.g. Shop rent")
        col1, col2, col3 = st.columns(3)
        category = col1.selectbox("Category", config.EXPENSE_CATEGORIES)
        amount = col2.number_input("Amount (Rs.)", min_value=0.0, step=100.0, value=0.0)
        expense_date = col3.date_input("Date", value=date.today())
        notes = st.text_input("Notes (optional)")
        submitted = st.form_submit_button("Save expense", type="primary")

    if submitted:
        try:
            add_expense(title, category, amount, expense_date.isoformat(), notes)
        except ValueError as error:
            st.error(str(error))
        else:
            flash(f"✅ Expense '{title.strip()}' was saved.")
            st.rerun()

    st.markdown("#### Expenses in this period")
    df = list_expenses(start, end)
    if df.empty:
        st.info("No expenses in this period.")
        return
    st.caption(f"{len(df)} expense(s), total {money(df['amount'].sum())}")
    view = format_money_columns(df[["date", "title", "category", "amount", "notes"]], ["amount"])
    view.columns = ["Date", "Title", "Category", "Amount", "Notes"]
    show_table(view)

    with st.expander("Delete an expense"):
        labels = {int(r["id"]): f"{r['date']} - {r['title']} - {money(r['amount'])}"
                  for r in df.to_dict("records")}
        expense_id = st.selectbox("Choose an expense", list(labels.keys()),
                                  format_func=lambda i: labels[i], key="exp_del_select")
        confirm = st.checkbox("Yes, delete this expense", key=f"exp_del_{expense_id}")
        if st.button("🗑️ Delete expense", key=f"exp_del_btn_{expense_id}", disabled=not confirm):
            try:
                delete_expense(expense_id)
            except ValueError as error:
                st.error(str(error))
            else:
                flash("🗑️ Expense deleted.")
                st.rerun()


def _finance_reports_tab(start: str, end: str) -> None:
    st.write(f"Reports for **{start}** to **{end}** (open the files in Excel or Google Sheets).")
    sales = sales_report(start, end)
    expenses = list_expenses(start, end).drop(columns=["id"])
    products = list_products().drop(columns=["id"])

    col1, col2, col3 = st.columns(3)
    col1.download_button("⬇️ Sales report", _csv(sales), "shopwise_sales.csv", "text/csv",
                         disabled=sales.empty)
    col2.download_button("⬇️ Expenses report", _csv(expenses), "shopwise_expenses.csv", "text/csv",
                         disabled=expenses.empty)
    col3.download_button("⬇️ Products & stock", _csv(products), "shopwise_products.csv", "text/csv",
                         disabled=products.empty)


# ==========================================================================
# AI BUSINESS ASSISTANT
# ==========================================================================
# views/ai_assistant.py
# Smart tips (no AI needed) + a chat with Groq about your own shop data.

QUICK_QUESTIONS = [
    "How is my business doing?",
    "What should I restock first?",
    "How can I increase my profit?",
    "Which products should I promote?",
]


def render_ai_assistant() -> None:
    page_header("AI Business Assistant", "Get advice based on your own shop data")

    st.subheader("💡 Smart insights")
    st.caption("These tips are calculated from your data and work even without AI.")
    for tip in rule_based_insights():
        st.markdown(f"- {tip}")

    st.divider()
    st.subheader("💬 Ask the AI")

    if not is_ai_available():
        st.info("The AI chat is switched off because no Groq API key was found. "
                "Everything else in ShopWise AI still works.")
        with st.expander("How to turn on AI"):
            st.markdown(
                "1. Create a free key at **console.groq.com**.\n"
                "2. **Local:** create `.streamlit/secrets.toml` and add "
                '`GROQ_API_KEY = "your-key"`.\n'
                "3. **Streamlit Cloud:** App → Settings → Secrets → paste the same line.\n"
                "4. Restart the app."
            )
        return

    history = st.session_state.setdefault("chat_history", [])

    st.caption("Try a quick question:")
    cols = st.columns(2)
    clicked = None
    for index, question in enumerate(QUICK_QUESTIONS):
        if cols[index % 2].button(question, key=f"quick_q_{index}"):
            clicked = question

    typed = st.chat_input("Ask anything about your shop...")
    prompt = typed or clicked

    if prompt:
        history.append({"role": "user", "content": prompt})
        try:
            with st.spinner("Thinking..."):
                answer = ask(prompt, history[:-1])
            history.append({"role": "assistant", "content": answer})
        except AIUnavailableError as error:
            history.pop()  # remove the question that could not be answered
            st.error(str(error))

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if history and st.button("Clear chat", key="chat_clear"):
        st.session_state["chat_history"] = []
        st.rerun()


# ==========================================================================
# AI MARKETING ASSISTANT
# ==========================================================================
# views/ai_marketing.py
# Generate captions, descriptions and promotions in English, Urdu and Roman Urdu.

CUSTOM = "✏️ Type my own product"


def render_ai_marketing() -> None:
    page_header("AI Marketing Assistant", "Captions, descriptions and promotions in English, Urdu and Roman Urdu")

    if not is_ai_available():
        st.info("AI is off (no Groq key found). You can still generate a simple ready-made "
                "message. Add your key to get fully custom content.")

    products = list_products()
    pmap = {int(r["id"]): r for r in products.to_dict("records")}
    options = list(pmap.keys()) + [CUSTOM]

    choice = st.selectbox("Product", options, key="mk_product",
                          format_func=lambda o: o if o == CUSTOM
                          else f"{pmap[o]['name']} - {money(pmap[o]['sale_price'])}")
    if choice == CUSTOM:
        col1, col2 = st.columns([2, 1])
        product_name = col1.text_input("Product name", key="mk_custom_name")
        price = col2.number_input("Price (Rs.) - optional", min_value=0.0, step=10.0, value=0.0,
                                  key="mk_custom_price")
    else:
        product_name = pmap[choice]["name"]
        price = float(pmap[choice]["sale_price"])

    col1, col2, col3 = st.columns(3)
    content_type = col1.selectbox("What to create", CONTENT_TYPES, key="mk_type")
    language = col2.selectbox("Language", LANGUAGES, key="mk_lang")
    tone = col3.selectbox("Tone", TONES, key="mk_tone")

    details = st.text_area("Extra details (optional)", height=80, key="mk_details",
                           placeholder="e.g. 20% off this weekend, free delivery in Lahore, Eid special")
    hashtags = st.checkbox("Add hashtags", value=True, key="mk_hashtags")

    if st.button("✨ Generate", type="primary", key="mk_generate"):
        if not product_name.strip():
            st.error("Please enter a product name.")
        else:
            with st.spinner("Writing your content..."):
                text, used_ai, note = generate(
                    product_name.strip(), price, content_type, language, tone, details, hashtags)
            st.session_state["mk_output"] = text
            st.session_state["mk_meta"] = {"language": language, "used_ai": used_ai, "note": note}

    if "mk_output" in st.session_state:
        meta = st.session_state.get("mk_meta", {})
        st.markdown("#### Your content")
        if meta.get("note"):
            st.warning(meta["note"])

        if meta.get("language") == "Urdu":
            safe = html.escape(st.session_state["mk_output"]).replace("\n", "<br>")
            st.markdown(
                f'<div dir="rtl" style="font-size:1.25rem;line-height:2;padding:12px 16px;'
                f'border:1px solid #E2E8F0;border-radius:12px;background:#F8FAFC">{safe}</div>',
                unsafe_allow_html=True)

        st.text_area("You can edit the text before copying it", key="mk_output", height=220)
        st.download_button("⬇️ Download as text file", st.session_state["mk_output"].encode("utf-8"),
                           "shopwise_marketing.txt", "text/plain")


# ==========================================================================
# 7. MAIN APP
# ==========================================================================
# Main file. Run locally with:   streamlit run app.py

# set_page_config MUST be the first Streamlit command
st.set_page_config(
    page_title=f"{config.APP_NAME} - {config.APP_TAGLINE}",
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="auto",
)


PAGES = {
    "📊 Dashboard": render_dashboard,
    "📦 Products": render_products,
    "🗃️ Inventory": render_inventory,
    "🛒 Orders": render_orders,
    "👥 Customers": render_customers,
    "💰 Finance & Reports": render_finance,
    "🤖 AI Business Assistant": render_ai_assistant,
    "📣 AI Marketing Assistant": render_ai_marketing,
}


def database_is_empty() -> bool:
    row = fetch_one(
        "SELECT (SELECT COUNT(*) FROM products) + (SELECT COUNT(*) FROM orders)"
        " + (SELECT COUNT(*) FROM customers) AS total"
    )
    return row["total"] == 0


def sidebar() -> str:
    with st.sidebar:
        sidebar_brand()
        choice = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed", key="nav")
        st.divider()

        if is_ai_available():
            st.caption("🟢 AI is connected")
        else:
            st.caption("⚪ AI is off (add GROQ_API_KEY)")

        with st.expander("💾 Backup & restore"):
            st.caption("On Streamlit Cloud your data can reset when the app restarts. "
                       "Download a backup regularly.")
            st.download_button("⬇️ Download backup", export_backup_bytes(),
                               "shopwise_backup.db", "application/octet-stream",
                               key="backup_download")
            uploaded = st.file_uploader("Restore from a backup file",
                                        type=["db", "sqlite", "sqlite3"], key="backup_upload")
            if uploaded is not None and st.button("Restore this backup", key="backup_restore"):
                try:
                    restore_backup_bytes(uploaded.getvalue())
                except ValueError as error:
                    st.error(str(error))
                else:
                    flash("✅ Backup restored.")
                    st.rerun()
    return choice


def main() -> None:
    if "db_ready" not in st.session_state:
        init_db()
        st.session_state["db_ready"] = True

    inject_css()
    choice = sidebar()

    if database_is_empty():
        st.info("👋 Welcome to ShopWise AI! Your shop is empty. Add your own products, "
                "or load sample data to explore the app.")
        if st.button("🎁 Load demo data", type="primary", key="load_demo"):
            seed_demo_data()
            flash("✅ Demo data loaded. Explore every page!")
            st.rerun()

    try:
        PAGES[choice]()
    except Exception as error:  # show a friendly message instead of a crash
        st.error(f"Something went wrong on this page: {error}")
        with st.expander("Technical details"):
            st.exception(error)


main()
