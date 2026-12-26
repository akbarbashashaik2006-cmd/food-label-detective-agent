"""
SQLite-backed multi-person dietary preference & user authentication storage.

Manages family profiles as well as customer user registration and login credentials.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.models import UserProfile, PreferenceMatch, ProductData, DietType

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "preferences.db"

_PBKDF2_ITERATIONS = 200_000

# Plant-based phrases that contain "animal" words and must not trigger diet violations.
_PLANT_PHRASES = [
    "cocoa butter", "peanut butter", "shea butter", "nut butter", "almond butter",
    "coconut milk", "almond milk", "soy milk", "soya milk", "oat milk", "rice milk",
    "cashew milk", "coconut cream", "eggplant", "egg plant", "butternut",
    "milk thistle", "vegetable gelatin", "agar",
]
_NON_VEGAN_WORDS = [
    "honey", "gelatin", "gelatine", "whey", "casein", "caseinate", "lactose", "ghee",
    "butter", "milk", "cream", "cheese", "paneer", "egg", "eggs", "meat", "pork",
    "beef", "chicken", "fish", "anchovy", "shellfish", "lard", "tallow", "carmine",
]
_NON_VEGETARIAN_WORDS = [
    "gelatin", "gelatine", "meat", "pork", "beef", "chicken", "mutton", "fish",
    "anchovy", "tuna", "shrimp", "prawn", "lard", "tallow", "carmine", "rennet",
]


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    """Salted PBKDF2-SHA256 hash, stored as ``pbkdf2$iterations$salt$hash``."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), _PBKDF2_ITERATIONS
    ).hex()
    return f"pbkdf2${_PBKDF2_ITERATIONS}${salt}${digest}"


def _verify_password(password: str, stored: str) -> bool:
    """Check a password against a PBKDF2 hash or a legacy unsalted SHA-256 hash."""
    if stored.startswith("pbkdf2$"):
        try:
            _, iterations, salt, digest = stored.split("$", 3)
            candidate = hashlib.pbkdf2_hmac(
                "sha256", password.encode(), bytes.fromhex(salt), int(iterations)
            ).hex()
        except (ValueError, TypeError):
            return False
        return hmac.compare_digest(candidate, digest)
    legacy = hashlib.sha256(password.encode()).hexdigest()
    return hmac.compare_digest(legacy, stored)


def _find_word(text: str, words: list[str]) -> Optional[str]:
    """Return the first whole-word match from *words* in *text* (plant phrases removed)."""
    cleaned = text
    for phrase in _PLANT_PHRASES:
        cleaned = cleaned.replace(phrase, " ")
    for word in words:
        if re.search(rf"\b{re.escape(word)}\b", cleaned):
            return word
    return None


class PreferenceStore:
    """
    SQLite backend for user profiles, dietary rules, and customer accounts.
    """

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            # Table for dietary profiles
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    diet_type TEXT DEFAULT 'none',
                    allergens TEXT DEFAULT '[]',
                    sugar_limit_g REAL,
                    salt_limit_g REAL,
                    avoid_ingredients TEXT DEFAULT '[]',
                    created_at TEXT
                )
            """
            )

            # Table for customer account authentication
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    diet_type TEXT DEFAULT 'none',
                    allergens TEXT DEFAULT '[]',
                    smtp_email TEXT DEFAULT '',
                    smtp_pass TEXT DEFAULT '',
                    created_at TEXT
                )
            """
            )

            # Table for persistent customer scan history
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """
            )

            # Migrate: add newer columns if missing (for existing databases)
            for ddl in (
                "ALTER TABLE users ADD COLUMN smtp_email TEXT DEFAULT ''",
                "ALTER TABLE users ADD COLUMN smtp_pass TEXT DEFAULT ''",
                # NULL owner = shared default profile; otherwise the owning account's email
                "ALTER TABLE profiles ADD COLUMN owner_email TEXT",
                "ALTER TABLE scans ADD COLUMN barcode TEXT DEFAULT ''",
                "ALTER TABLE scans ADD COLUMN health_score INTEGER",
                "ALTER TABLE scans ADD COLUMN flags TEXT DEFAULT '[]'",
            ):
                try:
                    self.conn.execute(ddl)
                except sqlite3.OperationalError:
                    pass

            # Older databases: the profile auto-created at registration was inserted
            # within milliseconds of its user row. Link it to that account so other
            # customers no longer see it.
            self.conn.execute(
                """
                UPDATE profiles SET owner_email = (
                    SELECT u.email FROM users u
                    WHERE (julianday(profiles.created_at) - julianday(u.created_at)) * 86400.0
                          BETWEEN 0 AND 2
                    ORDER BY u.id DESC LIMIT 1
                )
                WHERE owner_email IS NULL AND id != (SELECT MIN(id) FROM profiles)
                """
            )

            # Ensure default profile exists
            cur = self.conn.execute("SELECT COUNT(*) FROM profiles")
            if cur.fetchone()[0] == 0:
                self.conn.execute(
                    """
                    INSERT INTO profiles (name, diet_type, allergens, sugar_limit_g, salt_limit_g, avoid_ingredients, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        "Default (Family)",
                        "none",
                        json.dumps(["milk", "peanuts"]),
                        12.5,
                        1.5,
                        json.dumps(["palm oil", "msg"]),
                        datetime.now().isoformat(),
                    ),
                )

    # ── User Account Methods (Registration & Login) ──

    def register_user(
        self,
        name: str,
        email: str,
        password: str,
        diet_type: str = "none",
        allergens: list[str] | None = None,
        smtp_email: str = "",
        smtp_pass: str = "",
    ) -> tuple[bool, str]:
        """
        Register a new customer account.

        Returns (success: bool, message: str).
        """
        email_clean = email.strip().lower()
        if not email_clean or "@" not in email_clean:
            return False, "Please enter a valid email address."
        if not password or len(password) < 6:
            return False, "Password must be at least 6 characters long."

        pwd_hash = _hash_password(password)
        allergens_json = json.dumps(allergens or [])

        try:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO users (name, email, password_hash, diet_type, allergens, smtp_email, smtp_pass, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        name.strip(),
                        email_clean,
                        pwd_hash,
                        diet_type,
                        allergens_json,
                        smtp_email.strip(),
                        smtp_pass.strip(),
                        datetime.now().isoformat(),
                    ),
                )

                # Also automatically create a corresponding profile
                self.conn.execute(
                    """
                    INSERT INTO profiles (name, diet_type, allergens, created_at, owner_email)
                    VALUES (?, ?, ?, ?, ?)
                """,
                    (
                        name.strip(),
                        diet_type,
                        allergens_json,
                        datetime.now().isoformat(),
                        email_clean,
                    ),
                )
            return True, f"Account successfully created for {email_clean}!"
        except sqlite3.IntegrityError:
            return False, f"An account with email {email_clean} already exists. Please login."

    def authenticate_user(self, email: str, password: str) -> tuple[bool, Optional[dict], str]:
        """
        Authenticate customer login.

        Returns (success: bool, user_dict: dict | None, message: str).
        """
        email_clean = email.strip().lower()

        cur = self.conn.execute(
            "SELECT * FROM users WHERE email = ?", (email_clean,)
        )
        row = cur.fetchone()

        if not row:
            return False, None, "No account found with this email. Please register."

        if not _verify_password(password, row["password_hash"]):
            return False, None, "Incorrect password. Please try again."

        # Upgrade legacy unsalted hashes transparently on successful login.
        if not row["password_hash"].startswith("pbkdf2$"):
            with self.conn:
                self.conn.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (_hash_password(password), row["id"]),
                )

        user_dict = {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "diet_type": row["diet_type"],
            "allergens": json.loads(row["allergens"] or "[]"),
            "smtp_email": row["smtp_email"] if "smtp_email" in row.keys() else "",
            "smtp_pass": row["smtp_pass"] if "smtp_pass" in row.keys() else "",
        }
        return True, user_dict, "Login successful!"

    def save_scan(
        self,
        user_email: str,
        product_name: str,
        risk_level: str,
        barcode: str = "",
        health_score: Optional[int] = None,
        flags: Optional[list[str]] = None,
    ) -> None:
        """Save a product scan to persistent history."""
        try:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO scans (user_email, product_name, risk_level, timestamp, barcode,
                                       health_score, flags)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        user_email.strip().lower(),
                        product_name.strip(),
                        risk_level.strip().lower(),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        (barcode or "").strip(),
                        health_score,
                        json.dumps(flags or []),
                    ),
                )
        except Exception:
            pass

    def get_user_scans(self, user_email: str, limit: int = 5) -> list[dict]:
        """Fetch the last N scans for a given user email (newest first)."""
        try:
            cur = self.conn.execute(
                """
                SELECT id, product_name, risk_level, timestamp, barcode, health_score, flags
                FROM scans
                WHERE user_email = ?
                ORDER BY id DESC LIMIT ?
            """,
                (user_email.strip().lower(), limit),
            )
            rows = []
            for row in cur.fetchall():
                item = dict(row)
                try:
                    item["flags"] = json.loads(item.get("flags") or "[]")
                except (TypeError, ValueError):
                    item["flags"] = []
                rows.append(item)
            return rows
        except Exception:
            return []

    def clear_user_scans(self, user_email: str) -> int:
        """Delete a customer's whole scan history. Returns the number of rows removed."""
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM scans WHERE user_email = ?", (user_email.strip().lower(),)
            )
        return cur.rowcount

    # ── Profile CRUD Methods ───────────────────────

    def add_profile(self, profile: UserProfile, owner_email: Optional[str] = None) -> int:
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO profiles (name, diet_type, allergens, sugar_limit_g, salt_limit_g, avoid_ingredients, created_at, owner_email)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    profile.name,
                    profile.diet_type,
                    json.dumps(profile.allergens),
                    profile.sugar_limit_g,
                    profile.salt_limit_g,
                    json.dumps(profile.avoid_ingredients),
                    profile.created_at,
                    owner_email.strip().lower() if owner_email else None,
                ),
            )
            return cur.lastrowid

    def get_profiles_for_user(self, email: str) -> list[UserProfile]:
        """Profiles visible to one customer: the shared default plus their own."""
        cur = self.conn.execute(
            """
            SELECT * FROM profiles
            WHERE id = (SELECT MIN(id) FROM profiles) OR owner_email = ?
            ORDER BY (owner_email IS NULL), id DESC
            """,
            ((email or "").strip().lower(),),
        )
        return [self._row_to_profile(r) for r in cur.fetchall()]

    def delete_user_profile(self, profile_id: int, owner_email: str) -> bool:
        """Delete a profile only if it belongs to *owner_email*."""
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM profiles WHERE id = ? AND owner_email = ?",
                (profile_id, (owner_email or "").strip().lower()),
            )
        return cur.rowcount > 0

    def update_profile(self, profile: UserProfile) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE profiles
                SET name = ?, diet_type = ?, allergens = ?, sugar_limit_g = ?, salt_limit_g = ?, avoid_ingredients = ?
                WHERE id = ?
            """,
                (
                    profile.name,
                    profile.diet_type,
                    json.dumps(profile.allergens),
                    profile.sugar_limit_g,
                    profile.salt_limit_g,
                    json.dumps(profile.avoid_ingredients),
                    profile.id,
                ),
            )

    def delete_profile(self, profile_id: int) -> None:
        profiles = self.get_all_profiles()
        if len(profiles) <= 1:
            return
        with self.conn:
            self.conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))

    def get_profile(self, profile_id: int) -> UserProfile | None:
        cur = self.conn.execute(
            "SELECT * FROM profiles WHERE id = ?", (profile_id,)
        )
        row = cur.fetchone()
        return self._row_to_profile(row) if row else None

    def get_all_profiles(self) -> list[UserProfile]:
        cur = self.conn.execute("SELECT * FROM profiles ORDER BY id ASC")
        return [self._row_to_profile(r) for r in cur.fetchall()]

    def get_default_profile(self) -> UserProfile:
        profiles = self.get_all_profiles()
        return profiles[0] if profiles else UserProfile(name="Default")

    # ── Product Compatibility Check ──────────────────

    def check_product(
        self,
        product: ProductData,
        profile_id: int | None = None,
    ) -> PreferenceMatch:
        profile = (
            self.get_profile(profile_id)
            if profile_id
            else self.get_default_profile()
        )
        if not profile:
            profile = UserProfile(name="Default")

        violations: list[str] = []

        # 1. Diet Type Checks
        diet = (profile.diet_type or "").lower()
        analysis_tags = [t.lower() for t in product.ingredients_analysis_tags]
        ingredients_txt = (product.ingredients_text or "").lower()

        if diet == DietType.VEGAN.value:
            if "non-vegan" in analysis_tags or "non vegan" in analysis_tags:
                violations.append("Product flagged as non-vegan by ingredient analysis.")
            if "milk" in product.allergens or "eggs" in product.allergens:
                violations.append("Contains dairy/egg allergens incompatible with Vegan diet.")
            word = _find_word(ingredients_txt, _NON_VEGAN_WORDS)
            if word:
                violations.append(f"Contains non-vegan ingredient: '{word}'")

        elif diet in (DietType.VEGETARIAN.value, DietType.PESCATARIAN.value):
            if diet == DietType.VEGETARIAN.value and (
                "non-vegetarian" in analysis_tags or "non vegetarian" in analysis_tags
            ):
                violations.append("Product flagged as non-vegetarian.")
            words = _NON_VEGETARIAN_WORDS
            if diet == DietType.PESCATARIAN.value:
                words = [w for w in words if w not in ("fish", "anchovy", "tuna", "shrimp", "prawn")]
            word = _find_word(ingredients_txt, words)
            if word:
                violations.append(f"Contains non-vegetarian ingredient: '{word}'")

        elif diet == DietType.DIABETIC_FRIENDLY.value:
            sugar = product.nutriments.get("sugar_100g", 0.0)
            if sugar > 5.0:
                violations.append(
                    f"Sugar ({sugar}g/100g) is above 5g/100g, the usual 'low sugar' ceiling for diabetic-friendly choices."
                )

        elif diet == DietType.KETO.value:
            carbs = product.nutriments.get("carbohydrates_100g")
            sugar = product.nutriments.get("sugar_100g", 0.0)
            if (carbs is not None and carbs > 10.0) or sugar > 5.0:
                violations.append(
                    "Carbohydrate/sugar content is too high for a keto diet "
                    f"(carbs: {carbs if carbs is not None else 'n/a'}g, sugar: {sugar}g per 100g)."
                )

        # 2. Allergen Checks
        prod_allergens = [a.lower() for a in product.allergens + product.traces]
        for user_allergen in profile.allergens:
            ua = user_allergen.lower().strip()
            if not ua:
                continue
            for pa in prod_allergens:
                if ua in pa or pa in ua:
                    violations.append(f"Contains declared allergen: '{user_allergen}'")
                    break

        # 3. Sugar Limit Check
        if profile.sugar_limit_g is not None:
            sugar = product.nutriments.get("sugar_100g", 0.0)
            if sugar > profile.sugar_limit_g:
                violations.append(
                    f"Sugar content ({sugar}g/100g) exceeds your profile limit ({profile.sugar_limit_g}g/100g)"
                )

        # 4. Salt Limit Check
        if profile.salt_limit_g is not None:
            salt = product.nutriments.get("salt_100g", 0.0)
            if salt > profile.salt_limit_g:
                violations.append(
                    f"Salt content ({salt}g/100g) exceeds your profile limit ({profile.salt_limit_g}g/100g)"
                )

        # 5. Avoid Ingredients Check
        for avoid in profile.avoid_ingredients:
            av = avoid.lower().strip()
            if av and av in ingredients_txt:
                violations.append(f"Contains restricted ingredient: '{avoid}'")

        is_compat = len(violations) == 0
        return PreferenceMatch(
            profile_name=profile.name,
            is_compatible=is_compat,
            violations=violations,
        )

    def _row_to_profile(self, row: sqlite3.Row) -> UserProfile:
        allergens = []
        avoid = []
        try:
            allergens = json.loads(row["allergens"]) if row["allergens"] else []
        except Exception:
            pass
        try:
            avoid = (
                json.loads(row["avoid_ingredients"])
                if row["avoid_ingredients"]
                else []
            )
        except Exception:
            pass

        return UserProfile(
            id=row["id"],
            name=row["name"],
            diet_type=row["diet_type"] or "none",
            allergens=allergens,
            sugar_limit_g=row["sugar_limit_g"],
            salt_limit_g=row["salt_limit_g"],
            avoid_ingredients=avoid,
            created_at=row["created_at"] or datetime.now().isoformat(),
        )

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
