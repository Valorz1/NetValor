// Mirrors the backend rules (backend/app/api/auth.py, app/memory.py, app/security.py). The server stays the authority.
export const MIN_PASSWORD = 12;
export const MAX_PASSWORD = 128;
const USER_ID = /^[a-z0-9][a-z0-9_-]{2,31}$/;

export type Errors = { username?: string; password?: string };

export function validate(username: string, password: string): Errors {
  const errors: Errors = {};
  if (!USER_ID.test(username)) {
    errors.username = "Use 3–32 lowercase letters, numbers, - or _, starting with a letter or number.";
  }
  const length = [...password].length; // code points, like the backend's len()
  if (length < MIN_PASSWORD) errors.password = `Use at least ${MIN_PASSWORD} characters.`;
  else if (length > MAX_PASSWORD) errors.password = `Use ${MAX_PASSWORD} characters or fewer.`;
  else if (new Set(password).size < 4) errors.password = "That's too simple. Use a longer, more varied passphrase.";
  else if (password.toLowerCase() === username.toLowerCase()) errors.password = "Your password can't be the same as your username.";
  return errors;
}
