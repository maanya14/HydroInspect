import React, { createContext, useContext, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { LoginPage } from '../pages/LoginPage';
import { User } from '../types';

const TOKEN_KEY = 'hydroinspect_token';

const readToken = (): string | null => {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
};

const writeToken = (token: string | null) => {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable: the session lasts for this page load only */
  }
};

// Accounts created by backend/app/seed.py show their real names; everyone else is "User<n>".
const SEEDED_ACCOUNT_EMAILS = ['inspector@hydroinspect.gov.in', 'admin@hydroinspect.gov.in'];

/**
 * Name shown in the UI. The seed runs on an empty database before the API serves any
 * request, so seeded accounts always hold ids 1..N and registered users get ids N+1, N+2...
 * which map to User1, User2...
 */
export const getDisplayName = (user: User): string => {
  if (SEEDED_ACCOUNT_EMAILS.includes(user.email)) return user.full_name;
  return `User${Math.max(1, user.id - SEEDED_ACCOUNT_EMAILS.length)}`;
};

interface AuthContextValue {
  user: User;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

/** Access the signed-in user and logout action from any component inside AuthGate. */
export const useAuth = (): AuthContextValue => {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside <AuthGate>');
  return ctx;
};

/**
 * Shows the login page until the user signs in via the existing /api/auth/login endpoint.
 * The JWT is kept in sessionStorage and re-validated against /api/auth/me on reload.
 */
export const AuthGate: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState<boolean>(() => readToken() !== null);

  useEffect(() => {
    const token = readToken();
    if (!token) return;
    fetch('/api/auth/me', { headers: { Authorization: `Bearer ${token}` } })
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((me: User) => setUser(me))
      .catch(() => writeToken(null))
      .finally(() => setChecking(false));
  }, []);

  if (checking) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-slate-50">
        <Loader2 className="w-6 h-6 text-sky-600 animate-spin" />
      </div>
    );
  }

  if (!user) {
    return (
      <LoginPage
        onLogin={(token, loggedIn) => {
          writeToken(token);
          setUser(loggedIn);
        }}
      />
    );
  }

  const logout = () => {
    writeToken(null);
    setUser(null);
  };

  return <AuthContext.Provider value={{ user, logout }}>{children}</AuthContext.Provider>;
};

export default AuthGate;
