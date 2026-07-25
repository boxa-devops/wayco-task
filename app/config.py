from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    DATABASE_URL: str = "postgresql+psycopg://wayco:wayco@localhost:5433/wayco"
    ANTHROPIC_API_KEY: str = ""
    DEEPGRAM_API_KEY: str = ""
    ELEVENLABS_API_KEY: str = ""
    DEFAULT_TENANT_ID: str = "00000000-0000-0000-0000-000000000001"

    # --- voice ---------------------------------------------------------
    # Flash tier: the latency budget on a phone call does not survive a
    # higher-quality model.
    ELEVENLABS_MODEL: str = "eleven_flash_v2_5"
    ELEVENLABS_VOICE_ID: str = "21m00Tcm4TlvDq8ikWAM"
    DEEPGRAM_MODEL: str = "nova-3-general"
    VOICE_IN_SAMPLE_RATE: int = 16000
    VOICE_OUT_SAMPLE_RATE: int = 24000
    RECORDINGS_DIR: str = "recordings"

    # --- comms ---------------------------------------------------------
    # "fake" records SMS to the case timeline and sends nothing. Flipping
    # this to "twilio" is the whole switch -- see comms.sms.get_sms_client.
    SMS_BACKEND: str = "fake"
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: str = ""
    TWILIO_FROM_NUMBER: str = ""

    # --- documents -----------------------------------------------------
    DOCUMENTS_DIR: str = "documents"

    # --- the firm ------------------------------------------------------
    # Letterhead for the LOR. One firm per deployment, so settings beat a
    # `firms` table until the day the product is multi-firm.
    FIRM_NAME: str = "Harbor & Vance LLP"
    FIRM_TAGLINE: str = "Personal Injury Trial Attorneys"
    FIRM_STREET: str = "1200 Wilshire Boulevard, Suite 900"
    FIRM_CITY_STATE_ZIP: str = "Los Angeles, CA 90017"
    FIRM_PHONE: str = "(213) 555-0142"
    FIRM_FAX: str = "(213) 555-0143"
    FIRM_EMAIL: str = "records@harborvance.example"
    FIRM_ATTORNEY: str = "Dana R. Vance"
    FIRM_ATTORNEY_TITLE: str = "Partner"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
