from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker,DeclarativeBase
from app.config import settings

engine = create_engine(settings.database_url) # DB 연결 통로
SessionLocal = sessionmaker(bind=engine) # 세션을 찍어내는 함수 

class Base(DeclarativeBase): #모든 Entity의 부모 클래스
    pass

def get_db():
    db=SessionLocal()
    try:
        yield db
    finally:
        db.close()
