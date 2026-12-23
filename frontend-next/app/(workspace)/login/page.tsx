import type { Metadata } from "next";
import { Suspense } from "react";
import { Loading } from "../../_components/basics";
import { SignInPage } from "./SignInPage";

export const metadata: Metadata = { title: "Sign in" };

export default function LoginPage() {
  return (
    <>
      <h1 className="title">Sign in</h1>
      <p className="lede">Reading the law, comparing it and searching it need no sign-in. Keeping results in a matter does.</p>
      <Suspense fallback={<Loading label="Checking the sign-in" />}>
        <SignInPage />
      </Suspense>
    </>
  );
}
