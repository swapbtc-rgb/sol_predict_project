from dabase import SessionLocal, engine, Base
from crud import (
    create_or_update_google_user,
    get_user_by_email,
    get_user_by_google_sub,
    get_all_users,
    deactivate_user,
)


def main():
    Base.metadata.create_all(bind=engine)

    session = SessionLocal()

    try:
        print("Start users DB test...\n")

        user = create_or_update_google_user(
            session=session,
            google_sub="google-sub-123",
            email="test@example.com",
            name="Test User",
            picture_url="https://example.com/avatar.png",
        )

        print(f"User created/updated: {user}")
        print(f"id={user.id}, email={user.email}, name={user.name}")
        print()

        found_by_email = get_user_by_email(
            session=session,
            email="test@example.com",
        )

        print("Found by email:")
        print(found_by_email)
        print()

        found_by_google_sub = get_user_by_google_sub(
            session=session,
            google_sub="google-sub-123",
        )

        print("Found by google_sub:")
        print(found_by_google_sub)
        print()

        print("All users:")

        users = get_all_users(session=session, limit=10)

        for item in users:
            print(f"{item.id}. {item.email} | {item.name} | active={item.is_active}")

        print()

        success = deactivate_user(
            session=session,
            user_id=user.id,
        )

        print("Deactivate success:", success)
        print()

        print("All users after deactivate:")

        users = get_all_users(session=session, limit=10)

        for item in users:
            print(f"{item.id}. {item.email} | {item.name} | active={item.is_active}")

    except Exception as e:
        print(f"Error: {e}")
        session.rollback()

    finally:
        session.close()
        print("\nSession closed.")


if __name__ == "__main__":
    main()