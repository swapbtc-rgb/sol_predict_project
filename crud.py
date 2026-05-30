from datetime import datetime
from sqlalchemy.orm import Session
from models import User


def create_user(
    session: Session,
    email: str,
    google_sub: str | None = None,
    name: str | None = None,
    picture_url: str | None = None,
    auth_provider: str = "google") -> User:

    new_user = User(
        email=email,
        google_sub=google_sub,
        name=name,
        picture_url=picture_url,
        auth_provider=auth_provider,
        last_login_at=datetime.utcnow(),
    )

    session.add(new_user)
    session.commit()
    session.refresh(new_user)

    return new_user


def get_user_by_email(session: Session, email: str) -> User | None:
    return session.query(User).filter(User.email == email).first()


def get_user_by_google_sub(session: Session, google_sub: str) -> User | None:
    return session.query(User).filter(User.google_sub == google_sub).first()


def get_user_by_id(session: Session, user_id: int) -> User | None:
    return session.query(User).filter(User.id == user_id).first()


def get_all_users(session: Session, limit: int = 20) -> list[User]:
    return session.query(User).limit(limit).all()


def create_or_update_google_user(
    session: Session,
    google_sub: str,
    email: str,
    name: str | None = None,
    picture_url: str | None = None,
) -> User:
    user = get_user_by_google_sub(session, google_sub)

    if user is None:
        user = get_user_by_email(session, email)

    if user is None:
        return create_user(
            session=session,
            google_sub=google_sub,
            email=email,
            name=name,
            picture_url=picture_url,
            auth_provider="google",
        )

    user.google_sub = google_sub
    user.email = email
    user.name = name
    user.picture_url = picture_url
    user.last_login_at = datetime.utcnow()
    user.updated_at = datetime.utcnow()

    session.commit()
    session.refresh(user)

    return user


def deactivate_user(session: Session, user_id: int) -> bool:
    user = get_user_by_id(session, user_id)

    if user is None:
        return False

    user.is_active = False
    user.updated_at = datetime.utcnow()

    session.commit()

    return True