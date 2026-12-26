"""
Customer Health Report & Food Notification Service.

Sends registered customers personalized updates containing:
1. What they have done in the app (recent scan history summary).
2. Daily healthy food tips.
3. Daily recommendations of what they can eat based on their dietary profile.

Supports Resend API and standard SMTP.
"""

from __future__ import annotations

import json
import os
import smtplib
import threading
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
from pathlib import Path
from typing import Optional, Any

try:
    import resend
    RESEND_AVAILABLE = True
except ImportError:
    RESEND_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
LEGACY_CONFIG = PROJECT_ROOT / "data" / "email_config.json"


def _read_env_file() -> dict[str, str]:
    """Minimal ``.env`` reader (KEY=value lines) so no extra package is needed."""
    values: dict[str, str] = {}
    if not ENV_FILE.is_file():
        return values
    try:
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = val.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


def _setting(name: str) -> str:
    """Environment variable first, then the project's ``.env`` file."""
    return os.getenv(name) or _read_env_file().get(name, "")


EMAIL_LOG = PROJECT_ROOT / "data" / "logs" / "email.log"


def _mask(address: str) -> str:
    name, _, domain = (address or "").partition("@")
    return f"{name[:2]}***@{domain}" if domain else "***"


def log_email_result(kind: str, recipient: str, ok: bool, message: str) -> None:
    """Append one line per send attempt so failures are never silent."""
    try:
        from datetime import datetime

        EMAIL_LOG.parent.mkdir(parents=True, exist_ok=True)
        safe = message.replace(recipient or "\0", _mask(recipient)) if recipient else message
        with EMAIL_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{kind}\t{_mask(recipient)}\t"
                     f"{'OK' if ok else 'FAILED'}\t{safe}\n")
    except OSError:
        pass


def send_in_background(func, *args, **kwargs) -> None:
    """Send an email without blocking the UI (SMTP can take several seconds); log the outcome."""
    recipient = str(args[0]) if args else str(kwargs.get("recipient_email", ""))

    def run() -> None:
        try:
            ok, message = func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            ok, message = False, f"[ERROR] {exc}"
        log_email_result(getattr(func, "__name__", "email"), recipient, ok, message)
        if not ok:
            print(f"[mailer] {getattr(func, '__name__', 'email')} failed: {message.replace(recipient, _mask(recipient))}")

    threading.Thread(target=run, daemon=True).start()


def email_is_configured() -> bool:
    """True when emails are switched on and a delivery method has credentials."""
    if _setting("EMAIL_NOTIFICATIONS").strip().lower() in ("0", "off", "false", "no"):
        return False
    if _setting("RESEND_API_KEY") and RESEND_AVAILABLE:
        return True
    if _setting("SMTP_USER") and _setting("SMTP_PASS"):
        return True
    if LEGACY_CONFIG.is_file():
        try:
            cfg = json.loads(LEGACY_CONFIG.read_text(encoding="utf-8"))
            return bool(cfg.get("smtp_user") and cfg.get("smtp_pass"))
        except (OSError, ValueError):
            return False
    return False


def get_daily_tips() -> list[str]:
    """Provide structured daily healthy nutrition tips."""
    return [
        "Include more prebiotic-rich foods like garlic, onions, and bananas to support your gut microbiome.",
        "Eat the rainbow! Naturally vibrant foods contain high concentrations of life-boosting antioxidants.",
        "Check ingredient lists for hidden trans fats, often listed as 'partially hydrogenated oil'.",
        "Keep daily added sugar intake below 25 grams (approx. 6 teaspoons) to minimize cardiovascular risks.",
        "Limit ultra-processed foods (NOVA Group 4) that contain emulsifiers and artificial sweeteners."
    ]


def get_what_to_eat_recommendations(diet_type: str) -> dict[str, str]:
    """Generate daily healthy eating plan suggestions based on diet type."""
    diet = (diet_type or "").lower().strip()
    
    if "vegan" in diet:
        return {
            "breakfast": "Steel-cut oatmeal topped with flaxseeds, fresh blueberries, and a splash of oat milk.",
            "lunch": "Mediterranean grain bowl: Quinoa, roasted chickpeas, cucumber, cherry tomatoes, and tahini.",
            "dinner": "Rich red lentil curry with spinach, served over brown rice or cauliflower rice.",
            "snack": "A handful of raw walnuts and organic apple slices."
        }
    elif "vegetarian" in diet:
        return {
            "breakfast": "Scrambled organic eggs on toasted sourdough with sliced avocado and cherry tomatoes.",
            "lunch": "High-protein paneer or tofu salad with mixed leafy greens, walnuts, and olive oil dressing.",
            "dinner": "Roasted sweet potato stuffed with black beans, corn, and dollop of Greek yogurt.",
            "snack": "Spiced roasted pumpkin seeds or Greek yogurt with raw berries."
        }
    elif "gluten" in diet:
        return {
            "breakfast": "Warm chia pudding made with coconut milk, topped with sliced banana and pumpkin seeds.",
            "lunch": "Grilled wild-caught salmon salad with mixed greens, avocado, and lemon-herb vinaigrette.",
            "dinner": "Stir-fried chicken breast or firm tofu with broccoli, carrots, and bell peppers over quinoa.",
            "snack": "Crisp cucumber slices with homemade hummus."
        }
    else:
        return {
            "breakfast": "Two poached eggs, sautéed baby spinach, and a slice of sprouted grain bread.",
            "lunch": "Grilled chicken breast wrap with romaine lettuce, tomatoes, and a light olive oil drizzle.",
            "dinner": "Baked cod fillet with steamed asparagus and roasted sweet potato wedges.",
            "snack": "Assorted raw almonds, cashews, and a piece of seasonal fruit."
        }


def _build_personalized_report_html(
    user_name: str,
    recipient_email: str,
    diet_type: str,
    recent_scans: list[dict[str, Any]]
) -> str:
    """Build a rich, beautiful HTML report containing the user's scan summary, daily tips, and meal plan."""
    tips = get_daily_tips()
    what_to_eat = get_what_to_eat_recommendations(diet_type)
    user_name = escape(user_name or "there")
    diet_type = escape((diet_type or "custom").replace("_", " "))

    # Compile recent scans into HTML list
    scans_html = ""
    if recent_scans:
        scans_html += "<ul style='padding-left: 20px; color: #334155; font-size: 14px; line-height: 1.6;'>"
        for scan in recent_scans:
            prod_name = escape(str(scan.get("product_name", "Unknown Product")))
            risk = escape(str(scan.get("risk_level", "unknown")).upper())
            time_str = escape(str(scan.get("timestamp", "")))
            color = "#10b981" if "LOW" in risk else ("#f59e0b" if "MED" in risk else "#ef4444")
            scans_html += f"""
                <li style='margin-bottom: 6px;'>
                    <strong>{prod_name}</strong> - 
                    <span style='color: {color}; font-weight: 700;'>{risk} RISK</span> 
                    <span style='color: #64748b; font-size: 12px;'>({time_str})</span>
                </li>
            """
        scans_html += "</ul>"
    else:
        scans_html = "<p style='color: #64748b; font-size: 14px; font-style: italic;'>No scans recorded yet. Go scan some products to see your summary!</p>"

    # Compile daily tips into list
    tips_html = "<ol style='padding-left: 20px; color: #475569; font-size: 14px; line-height: 1.6;'>"
    for t in tips:
        tips_html += f"<li style='margin-bottom: 8px;'>{t}</li>"
    tips_html += "</ol>"

    # Build the complete template
    return f"""
    <!DOCTYPE html>
    <html>
        <head><meta name="viewport" content="width=device-width, initial-scale=1.0"/></head>
        <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; background-color: #f8fafc; padding: 15px; margin: 0;">
            <div style="max-width: 550px; margin: 0 auto; background-color: #ffffff; border-radius: 20px; padding: 30px; border: 1px solid #e2e8f0; box-shadow: 0 10px 30px rgba(0,0,0,0.05);">
                
                <!-- Header -->
                <div style="text-align: center; margin-bottom: 25px; border-bottom: 2px solid #f1f5f9; padding-bottom: 20px;">
                    <h2 style="color: #0d9488; margin: 0; font-size: 24px; font-weight: 800; letter-spacing: -0.02em;">🔍 Food Label Detective AI</h2>
                    <p style="color: #64748b; font-size: 14px; margin-top: 4px;">Your Personalized Daily Health & Nutrition Report</p>
                </div>
                
                <p style="font-size: 16px; color: #1e293b;">Hello <strong>{user_name}</strong>,</p>
                <p style="font-size: 15px; color: #334155; line-height: 1.5;">Welcome back to your dashboard! Here is a summary of your recent activities, custom daily healthy food tips, and what you can eat today.</p>
                
                <!-- Recent Scan History -->
                <div style="background-color: #f8fafc; padding: 18px; border-radius: 14px; border: 1px solid #e2e8f0; margin: 20px 0;">
                    <h3 style="margin: 0 0 10px 0; color: #0f172a; font-size: 16px; font-weight: 700;">📊 Your Scan Activity ("What you've done"):</h3>
                    {scans_html}
                </div>

                <!-- Daily Eating Plan -->
                <div style="background: linear-gradient(135deg, #f0fdf4 0%, #ccfbf1 100%); padding: 20px; border-radius: 14px; border-left: 5px solid #0d9488; margin: 25px 0;">
                    <h3 style="margin: 0 0 12px 0; color: #0f766e; font-size: 16px; font-weight: 700;">🥑 Daily Health Menu ({diet_type.title()} Plan):</h3>
                    <table style="width: 100%; border-collapse: collapse; font-size: 14px; color: #134e4a;">
                        <tr>
                            <td style="padding: 6px 0; font-weight: 700; width: 90px; vertical-align: top;">Breakfast:</td>
                            <td style="padding: 6px 0;">{what_to_eat['breakfast']}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; font-weight: 700; vertical-align: top;">Lunch:</td>
                            <td style="padding: 6px 0;">{what_to_eat['lunch']}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; font-weight: 700; vertical-align: top;">Dinner:</td>
                            <td style="padding: 6px 0;">{what_to_eat['dinner']}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; font-weight: 700; vertical-align: top;">Healthy Snack:</td>
                            <td style="padding: 6px 0;">{what_to_eat['snack']}</td>
                        </tr>
                    </table>
                </div>

                <!-- Daily Health Tips -->
                <div style="margin: 25px 0; padding-top: 10px;">
                    <h3 style="margin: 0 0 12px 0; color: #1e293b; font-size: 16px; font-weight: 700;">💡 Daily Healthy Food Tips:</h3>
                    {tips_html}
                </div>

                <!-- Footer -->
                <hr style="border: none; border-top: 1px solid #e2e8f0; margin: 25px 0;" />
                <p style="font-style: italic; color: #64748b; font-size: 13px; text-align: center; margin: 0;">
                    "Every time you eat or drink, you are either feeding disease or fighting it." - Dr. Ann Wigmore
                </p>
            </div>
        </body>
    </html>
    """


def send_welcome_registration_email(
    recipient_email: str,
    user_name: str = "Valued Customer",
    diet_type: str = "custom",
    sender_email: Optional[str] = None,
    sender_password: Optional[str] = None,
    resend_api_key: Optional[str] = None,
    *args,
    **kwargs
) -> tuple[bool, str]:
    """Send welcome email upon registration with initial activity report."""
    subject = "🎉 Welcome to Food Label Detective - Your Health Report Is Ready"
    html_content = _build_personalized_report_html(user_name, recipient_email, diet_type, [])
    return _send_report_email(
        recipient_email, subject, html_content,
        sender_email, sender_password, resend_api_key
    )


def send_login_notification(
    recipient_email: str,
    user_name: str = "Valued Customer",
    sender_email: Optional[str] = None,
    sender_password: Optional[str] = None,
    resend_api_key: Optional[str] = None,
    recent_scans: Optional[list[dict[str, Any]]] = None,
    diet_type: str = "custom",
    *args,
    **kwargs
) -> tuple[bool, str]:
    """Send login notification email containing user activity report, healthy food tips, and food suggestions."""
    subject = "📊 Food Label Detective - Your Active Activity & Health Report"
    html_content = _build_personalized_report_html(user_name, recipient_email, diet_type, recent_scans or [])
    return _send_report_email(
        recipient_email, subject, html_content,
        sender_email, sender_password, resend_api_key
    )


def _send_report_email(
    recipient_email: str,
    subject: str,
    html_content: str,
    sender_email: Optional[str] = None,
    sender_password: Optional[str] = None,
    resend_api_key: Optional[str] = None,
) -> tuple[bool, str]:
    """Underlying sender supporting Resend API key and SMTP delivery methods."""
    if not recipient_email or "@" not in recipient_email:
        return False, "Invalid email address format."

    # Method 1: Resend API
    api_key = resend_api_key or _setting("RESEND_API_KEY")
    if api_key and RESEND_AVAILABLE:
        try:
            resend.api_key = api_key
            params = {
                "from": "Food Label Detective <onboarding@resend.dev>",
                "to": [recipient_email],
                "subject": subject,
                "html": html_content,
            }
            resend.Emails.send(params)
            return True, f"[SUCCESS] Report successfully sent to {recipient_email} via Resend."
        except Exception as exc:
            return False, f"[RESEND ERROR] {exc}"

    # Method 2: SMTP
    user = sender_email or _setting("SMTP_USER")
    pwd = sender_password or _setting("SMTP_PASS")

    # Legacy fallback: data/email_config.json (kept for compatibility; prefer .env)
    if (not user or not pwd) and LEGACY_CONFIG.is_file():
        try:
            config = json.loads(LEGACY_CONFIG.read_text(encoding="utf-8"))
            user = config.get("smtp_user")
            pwd = config.get("smtp_pass")
        except (OSError, ValueError):
            pass

    if user and pwd:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = user
            msg["To"] = recipient_email
            msg.attach(MIMEText(html_content, "html"))

            server_host = "smtp.gmail.com"
            port = 587
            if "outlook" in user.lower() or "hotmail" in user.lower():
                server_host = "smtp-mail.outlook.com"
            elif "yahoo" in user.lower():
                server_host = "smtp.mail.yahoo.com"

            with smtplib.SMTP(server_host, port, timeout=10) as server:
                server.starttls()
                server.login(user, pwd)
                server.sendmail(user, [recipient_email], msg.as_string())
            return True, f"[SUCCESS] Report successfully sent to {recipient_email} via SMTP."
        except Exception as exc:
            return False, f"[SMTP ERROR] {exc}"

    return False, (
        "Email not configured. Add RESEND_API_KEY (free at resend.com) or "
        "SMTP_USER / SMTP_PASS (a Gmail App Password) to the .env file."
    )
