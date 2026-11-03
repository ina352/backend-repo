import base64
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

load_dotenv()


def resolve_api_key():
    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(key_name)
        if value and value.strip():
            return value.strip()
    return None


DEFAULT_TEXT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-2.5-flash-image")

app = FastAPI(title="소상공인 AI 홍보물 제작 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = resolve_api_key()
llm = ChatGoogleGenerativeAI(model=DEFAULT_TEXT_MODEL, google_api_key=api_key) if api_key else None


class PromoOutput(BaseModel):
    main_headline: str = Field(description="소비자의 눈길을 사로잡는 한 줄 카피")
    body_content: str = Field(description="본문 상세 설명 및 이벤트 정보")
    hashtags: list[str] = Field(description="추천 해시태그 5개 이상 목록")


parser = JsonOutputParser(pydantic_object=PromoOutput)

prompt = PromptTemplate(
    template="""당신은 소상공인을 돕는 전문 마케터입니다.
아래 매장 정보를 바탕으로 SNS 홍보 문구를 작성해주세요.

- 업종: {store_type}
- 대표 메뉴/상품: {menu}
- 이벤트/할인 정보: {event}
- 분위기: {style}

{format_instructions}""",
    input_variables=["store_type", "menu", "event", "style"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser if llm else None


class PromoRequest(BaseModel):
    store_type: str
    menu: str
    event: str
    style: str


class ImageRequest(BaseModel):
    prompt: str | None = None
    store_type: str = ""
    menu: str = ""
    event: str = ""
    style: str = ""


@app.get("/")
def read_root():
    return {"status": "ok", "message": "소상공인 AI 홍보물 자동 제작 서버 작동 중"}


@app.post("/api/generate-text")
def generate_promo_text(req: PromoRequest):
    if chain is None:
        raise HTTPException(
            status_code=500,
            detail="유효한 Gemini API 키가 없습니다. Google AI Studio 또는 Google Cloud 콘솔에서 GEMINI_API_KEY를 발급해서 .env에 넣어 주세요.",
        )

    try:
        result = chain.invoke(
            {
                "store_type": req.store_type,
                "menu": req.menu,
                "event": req.event,
                "style": req.style,
            }
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/generate-image")
def generate_promo_image(req: ImageRequest):
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="유효한 Gemini API 키가 없습니다. Google AI Studio 또는 Google Cloud 콘솔에서 GEMINI_API_KEY를 발급해서 .env에 넣어 주세요.",
        )

    prompt_text = req.prompt or (
        f"{req.store_type} 매장, {req.menu}, {req.event}. {req.style} 톤으로 제작된 "
        "브랜드 이미지. 세련된 광고 포스터, 깔끔한 레이아웃, 고급스러운 분위기, 부드러운 조명."
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=DEFAULT_IMAGE_MODEL,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        image_part = None
        for part in getattr(response.candidates[0].content, "parts", []):
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                image_part = inline
                break

        if image_part is None:
            raise HTTPException(status_code=500, detail="이미지 생성 결과가 비어 있습니다.")

        image_bytes = image_part.data
        if isinstance(image_bytes, str):
            image_bytes = base64.b64decode(image_bytes)

        encoded = base64.b64encode(image_bytes).decode("utf-8")
        mime_type = getattr(image_part, "mime_type", None) or "image/png"

        return {
            "image_url": f"data:{mime_type};base64,{encoded}",
            "prompt": prompt_text,
        }
    except Exception as exc:
        detail = str(exc)
        if "RESOURCE_EXHAUSTED" in detail or "quota" in detail.lower() or "429" in detail:
            raise HTTPException(
                status_code=429,
                detail="Gemini 이미지 무료 사용량이 초과되었습니다. 잠시 후 다시 시도하거나 Google AI Studio에서 할당량을 확인해 주세요.",
            ) from exc
        raise HTTPException(status_code=500, detail=detail) from exc