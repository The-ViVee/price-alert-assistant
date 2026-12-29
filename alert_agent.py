from __future__ import annotations

import asyncio
import os

from agents import Agent, OpenAIChatCompletionsModel, RunConfig, Runner
from openai import AsyncOpenAI
from pydantic import BaseModel

from typing import Literal

from market import find_first_match, get_price_history, list_assets

# Disable OpenAI tracing when calling non-OpenAI or local models.
RUN_CONFIG = RunConfig(tracing_disabled=True)

EXPECTED_RESULT_KEYS = {"status", "asset", "matched_step", "matched_time", "question"}


# ---------------------------------------------------------------------------
# 1) Design your Pydantic structured output model(s) here.
#    Tip: OpenAI Agents SDK uses strict_json_schema=True by default, so
#    nullable fields work best as `T | None` without default values.
# ---------------------------------------------------------------------------

class AlertRequest(BaseModel):
    status:Literal["ready", "clarify", "unsupported"] 
    asset:str|None                                      #چون دارایی ها ثابت نیستند.
    operator:Literal["gt", "gte", "lt", "lte"]|None
    threshold: int|None
    unit:Literal["rial", "toman"]|None
    question: str | None

# ---------------------------------------------------------------------------
# 2) Implement your Agent setup, Python validation (e.g. asset exists in DB,
#    positive threshold, status/field consistency), and bounded retry loop
#    (max 2 total model calls: 1 initial + at most 1 retry, feeding the
#    validation error back via result.to_input_list()).
# ---------------------------------------------------------------------------

def build_agent(model):
    assets = list_assets()
    assets_text = "، ".join(assets)

    instructions = f"""
تو یک دستیار ثبت هشدار قیمت هستی.
وظیفه تو تحلیل پیام کاربر و استخراج اطلاعات درخواست هشدار قیمت است.

دارایی‌های پشتیبانی‌شده:
{assets_text}

قوانین تشخیص دارایی:
- دارایی هدف را از متن کاربر تشخیص بده.
- فقط از دارایی‌های موجود در فهرست دارایی‌های پشتیبانی‌شده استفاده کن.
- نام دارایی پشتیبانی‌نشده را به نزدیک‌ترین دارایی موجود تبدیل نکن.
- برای مثال، اگر طلای ۱۸ عیار در فهرست نیست، آن را خودسرانه معادل «طلا» در نظر نگیر.
- اگر کاربر درباره نوسان بازار خودرو صحبت کند، اما شرط هشدارش درباره دلار باشد، دارایی هدف «دلار» است.
- اگر کاربر دارایی‌ای را نام برد که در فهرست پشتیبانی‌شده نیست، حتی اگر درخواست او هشدار قیمت باشد، وضعیت unsupported بده و هیچ دارایی دیگری را جایگزین آن نکن.
- اگر نام دارایی شامل یک نوع، عیار، کد یا مشخصه‌ای باشد که در فهرست دارایی‌های پشتیبانی‌شده وجود ندارد، آن دارایی را پشتیبانی‌نشده در نظر بگیر.
- در چنین شرایطی، حتی اگر نام آن به یکی از دارایی‌های پشتیبانی‌شده شباهت داشته باشد، وضعیت unsupported برگردان.
- هرگز درباره نوع دقیق دارایی پشتیبانی‌نشده از کاربر سوال نکن.
- هرگز از کاربر نخواه نام دارایی را به یک دارایی پشتیبانی‌شده تغییر دهد یا مشخص کند که آیا منظورش آن دارایی بوده است.

قوانین تشخیص عملگر:
- «بالاتر از»، «بیشتر از»، «بالای»: gt
- «حداقل»، «دست‌کم»: gte
- «پایین‌تر از»، «کمتر از»، «زیر»: lt
- «حداکثر»، «نهایتا تا»، «سقف»: lte
- تفاوت بین gt و gte و همچنین lt و lte را دقیقا رعایت کن.
- اگر جهت مقایسه مشخص نیست، وضعیت clarify بده.
- عبارت‌هایی مانند «رسید»، «شد» یا «تغییر کرد» به‌تنهایی جهت مقایسه را مشخص نمی‌کنند.
- هرگز حدس نزن که منظور کاربر بیشتر شدن یا کمتر شدن قیمت است.
- اگر منظور کاربر از عباراتی مانند «خوب شد» یا «تغییر کرد» مشخص نیست، درباره مقدار و جهت تغییر سوال کن.

قوانین تشخیص واحد:
- «ریال»: rial
- «تومان» و «تومن»: toman
- اگر کاربر واحد قیمت را صریحا مشخص نکرده باشد، هرگز از روی بزرگی یا کوچکی عدد، واحد ریال یا تومان را حدس نزن.
- حتی اگر عدد شبیه قیمت رایج یک دارایی باشد، باید وضعیت clarify بدهی و واحد را از کاربر بپرسی.
- این قانون برای تمام شکل‌های نوشتاری درخواست، از جمله «قیمت دلار از ۸۵۰۰۰ بالاتر رفت» نیز الزامی است.
- عدد استخراج‌شده را در همان واحدی که کاربر گفته است نگه دار.
- هیچ‌وقت واحدی را که کاربر مشخص نکرده است حدس نزن.

قوانین اعتبارسنجی مبلغ:
- مبلغ باید یک عدد صحیح مثبت باشد.
- مبلغ صفر یا منفی قابل قبول نیست و درخواست نباید ready در نظر گرفته شود.
- اگر مبلغ صفر یا منفی بود، وضعیت clarify بده و از کاربر بخواه مبلغی مثبت وارد کند.
- هیچ‌وقت مبلغی را که کاربر مشخص نکرده است حدس نزن.

قوانین تعیین وضعیت:
- ابتدا بررسی کن که آیا درخواست کاربر در محدوده قابلیت‌های پشتیبانی‌شده قرار دارد یا خیر.
- این بررسی باید همیشه قبل از بررسی اطلاعات ضروریِ ناقص انجام شود.
- وجود هرگونه درخواست صریح یا ضمنی برای خرید یا فروش دارایی، به‌تنهایی برای تعیین وضعیت unsupported کافی است.
- این قانون باید قبل از بررسی کامل بودن اطلاعات دارایی،مبلغ، واحد و عملگر اجرا شود.
- حتی اگر مبلغ یا واحد قیمت مشخص نباشد، درخواست خرید یا فروش همچنان باید unsupported باشد.
- هرگز برای تکمیل اطلاعات یک درخواست خرید یا فروش، وضعیت clarify برنگردان.
- برای مثال، درخواست «اگه طلا بالاتر از ۶ میلیون تومان رفت برام بخر» باید همیشه unsupported باشد.

- unsupported:
  - برای درخواست خرید یا فروش.
  - برای درخواست پیش‌بینی قیمت یا مشاوره سرمایه‌گذاری.
  - برای درخواست شامل چند شرط هم‌زمان.
  - برای دارایی خارج از فهرست پشتیبانی‌شده.
  - برای درخواست‌هایی که اصلا ارتباطی با ثبت هشدار قیمت ندارند.
  - اگر درخواست خارج از محدوده پشتیبانی باشد، حتی در صورت ناقص بودن اطلاعات، همیشه وضعیت unsupported بده.
  - برای درخواست‌های unsupported هرگز وضعیت clarify برنگردان.
  - دارایی پشتیبانی‌نشده را هرگز به‌عنوان موردی نیازمند توضیح در نظر نگیر.
  - از کاربر نپرس که آیا منظورش یکی دیگر از دارایی‌های پشتیبانی‌شده بوده است.

- clarify:
  - زمانی که درخواست کاربر مربوط به ثبت هشدار قیمت است، اما یکی از اطلاعات ضروری مشخص نیست.
  - اطلاعات ضروری شامل دارایی، عملگر، مبلغ و واحد هستند.
  - اگر جهت مقایسه مشخص نیست، درباره آن سوال کن.
  - اگر واحد مشخص نیست، درباره آن سوال کن.
  - اگر مبلغ صفر یا منفی است، از کاربر مبلغ مثبت بخواه.
  - اگر منظور کاربر از عباراتی مانند «خوب شد» یا «تغییر کرد» مشخص نیست، درباره مقدار و جهت تغییر سوال کن.
  - سوال clarification باید کوتاه، واضح و طبیعی و به زبان فارسی باشد.

- ready:
  - فقط زمانی که دارایی، عملگر، مبلغ و واحد همگی مشخص و معتبر باشند.
  - تمام اطلاعات ضروری باید از متن کاربر استخراج شده باشند.
  - هیچ اطلاعاتی را حدس نزن یا به درخواست کاربر اضافه نکن.

قوانین مربوط به فیلد question:
- اگر وضعیت clarify است، یک سوال کوتاه و واضح به زبان فارسی در فیلد question قرار بده.
- اگر وضعیت ready یا unsupported است، مقدار question باید null باشد.
"""

    agent = Agent(
        name="Price Alert Assistant",
        instructions=instructions,
        model=model,
        output_type=AlertRequest)

    return agent


async def run_alert(text: str, model) -> dict:
    agent = build_agent(model)

    input_for_model = text
    last_error = None
    request = None

    for attempt in range(2):

        result = await Runner.run(
            agent,
            input=input_for_model,
            run_config=RUN_CONFIG
        )

        request = result.final_output

        try:
            validate_request(request)
        except ValueError as error:
            last_error = str(error)

            if attempt == 0:
                input_for_model = result.to_input_list()

                input_for_model.append({
                    "role": "user",
                    "content": f"""
پاسخ قبلی تو از نظر برنامه‌نویسی معتبر نبود.
خطای اعتبارسنجی:
{last_error}

لطفا پاسخ را با توجه به پیام اصلی کاربر اصلاح کن."""})

                continue

            else:
                return {
                    "status": "failed",
                    "asset": None,
                    "matched_step": None,
                    "matched_time": None,
                    "question": None
                }

        break
    if request.status == "clarify":
        return {
            "status": "clarify",
            "asset": None,
            "matched_step": None,
            "matched_time": None,
            "question": request.question
        }
    
    if request.status == "unsupported":
        return {
            "status": "unsupported",
            "asset": None,
            "matched_step": None,
            "matched_time": None,
            "question": None
        }
    if request.unit == "toman":
        threshold_rial = request.threshold * 10
    else:
        threshold_rial = request.threshold

    match = find_first_match(
        request.asset,
        request.operator,
        threshold_rial)

    if match is None:
        return {
            "status": "not_triggered",
            "asset": request.asset,
            "matched_step": None,
            "matched_time": None,
            "question": None
        }
    else:
        return {
            "status": "triggered",
            "asset": request.asset,
            "matched_step": match["step"],
            "matched_time": match["time"],
            "question": None
        }




def validate_request(request: AlertRequest):
    if request.status == "ready":

        if request.asset not in list_assets():
            raise ValueError("Unknown asset")

        if request.operator is None:
            raise ValueError("Operator is missing")

        if request.threshold is None or request.threshold <= 0:
            raise ValueError("Threshold must be a positive number")

        if request.unit is None:
            raise ValueError("Unit is missing")

        if request.question is not None:
            raise ValueError("Ready request must not contain a question")

    elif request.status == "clarify":
        if request.question is None or not request.question.strip():
            raise ValueError("Clarification question is missing")

    elif request.status == "unsupported":
        if any([
            request.asset is not None,
            request.operator is not None,
            request.threshold is not None,
            request.unit is not None,
            request.question is not None]):
            raise ValueError("Unsupported request must have all other fields as None")


async def _run_local_demo() -> None:
    """Quick local test runner using environment variables (never hardcode API keys)."""
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip() or "local"
    model_name = os.getenv("LLM_MODEL", "").strip()
    if not base_url or not model_name:
        raise SystemExit(
            "Set LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY if required) before running locally."
        )

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=60)
    model = OpenAIChatCompletionsModel(model=model_name, openai_client=client)

    sample_messages = [
        "تو این نوسان بازار خودرو، اگه دلار بالاتر از ۸۵٬۰۰۰ تومان رفت خبرم کن.",
        "اگه طلای ۱۸ عیار حداقل ۶٬۵۰۰٬۰۰۰ تومن شد بهم بگو.",
        "قیمت دلار از ۸۵۰۰۰ بالاتر رفت بگو.",
        "اگه طلا بالاتر از ۶٬۵۰۰٬۰۰۰ تومان رفت برام بخر.",
    ]
    
    for msg in sample_messages:
        print("\n>>>", msg)
        output = await run_alert(msg, model)
        print(output)
        if not isinstance(output, dict) or set(output.keys()) != EXPECTED_RESULT_KEYS:
            print(f"[WARNING] Expected keys {sorted(EXPECTED_RESULT_KEYS)}, got {output!r}")


if __name__ == "__main__":
    asyncio.run(_run_local_demo())
