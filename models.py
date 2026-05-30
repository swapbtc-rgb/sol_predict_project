from datetime import datetime
from sqlalchemy import Column, Integer, Boolean, String, DateTime
from dabase import Base

class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True, index = True)
    google_sub = Column(String(255), unique=True, nullable=True, index = True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=True)
    picture_url = Column(String(500), nullable=True)
    auth_provider = Column(String(50), nullable=False, default="google")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_login_at = Column(DateTime, nullable=True)

    def __repr__(self):
        return f"<User(id={self.id}, email='{self.email}', provider='{self.auth_provider}')>"
if __name__ == "__main__":
    from dabase import engine, Base
    Base.metadata.create_all(bind=engine)
    print("✓ Tables created!")