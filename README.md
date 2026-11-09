# RentMate Sri Lanka

A full-stack room, boarding, hostel, and accommodation listing platform.

> Update this README to match the features and commands actually implemented in your project.

## Tech stack

- Frontend: Next.js / React
- Backend: NestJS / Node.js
- Database: PostgreSQL
- Authentication: Firebase Authentication (if enabled in this version)

## Repository structure

```text
rentmate-sri-lanka/
├── frontend/          # Next.js app (or your actual frontend folder)
├── backend/           # NestJS app (or your actual backend folder)
├── .env.example       # Shared environment-variable checklist, if needed
├── .gitignore
└── README.md
```

Your existing folders may have different names. Keep your real project structure; do not move files just to match this example.

## Prerequisites

- Node.js (use the version required by your project)
- npm, pnpm, or yarn (use the package manager already used by the project)
- PostgreSQL, or the hosted PostgreSQL provider configured for your project

## Setup

1. Clone the repository.
2. Install dependencies separately in each application folder.
3. Copy each `.env.example` to `.env` in the relevant folder.
4. Fill in local environment values. Never commit `.env` files or real credentials.
5. Start the backend and frontend using the scripts defined in their respective `package.json` files.

Example commands (adjust folder names and scripts to your project):

```bash
cd backend
npm install
npm run start:dev
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

## Environment variables

See `frontend/.env.example` and `backend/.env.example`. Variable names must match the ones used by your actual code.

## Database

Configure your PostgreSQL connection string in the backend environment file. Apply the migrations or database setup steps that your project already uses.

## Security

- Never commit `.env`, API keys, database passwords, Firebase private keys, JWT secrets, or service-account files.
- Do not put private credentials in frontend variables. Variables prefixed with `NEXT_PUBLIC_` are exposed to the browser.
- Rotate any secret that has already been pushed to a public repository.

## License

No license is included by default. Add one if you intend to grant reuse permissions.
