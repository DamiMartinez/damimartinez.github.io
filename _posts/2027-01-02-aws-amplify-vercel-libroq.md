---
layout: post
title: "Is AWS Amplify a Good Alternative to Vercel? My Christmas Project with LibroQ"
categories: [AWS, Next.js, PostgreSQL, Coding Agents]
image: /images/aws-amplify-libroq.png
---

Over Christmas I wanted to find out how far I could get with the free tier of AWS Amplify. If I were starting a new Next.js project, would I be as happy deploying it there as I would be on Vercel?

I tried it with [LibroQ](https://libroq.com), a little app I built to keep track of what I'm reading, organize books into collections and share reviews. It gave me a good excuse to try more than hosting. I needed a database, a way for readers to sign in and somewhere to test changes before putting them on my own domain.

The short answer is yes. What sold me on Amplify was what happened when I wanted to cache book searches.

![Deploying LibroQ on AWS Amplify, with the LibroQ wordmark and the pixelated Amplify butterfly.](/images/aws-amplify-libroq.svg)

## From a preview to libroq.com

The first thing Amplify Gen 3 asked me to do was copy a prompt and paste it into my AI coding agent. I liked that little detail. I could open LibroQ in Codex or Claude Code, paste the prompt and get started without having to figure out what to ask first. It made the whole setup feel surprisingly smooth.

Most of what the agent needed was right there in the repository. For example, here's the deployment section of my `amplify.jsonc` file.

```json
{
  "deploy": {
    "install": "npm ci",
    "build": "npx --yes @aws-amplifygen3/adapter-nextjs",
    "output_directory": ".amplify"
  }
}
```

I could ask an agent to make a change, review the SQL migration alongside the Next.js code and try it in preview. One of the things I tested there was signing in as a second reader and saving a book from someone else's review. That's the kind of thing I want to try before deploying to production.

Setting up both environments was straightforward, and so was pointing `libroq.com` at production and getting HTTPS working.

On Vercel, I like that pushing to a [branch automatically gives me a preview](https://vercel.com/docs/deployments/environments). Amplify also [integrates with GitHub](https://docs.aws.amazon.com/amplify/latest/userguide/pr-previews.html). Open a pull request and Amplify posts a preview URL right there in the PR. Push another commit and it updates the preview.

One limit worth knowing about if you want a separate database branch for each preview is that [Amplify's free Basic plan](https://aws.amazon.com/amplify/pricing/) allows **10 concurrent backend branches in total** across up to two backends. You can have more branches in GitHub, but only ten backend branches active at once.

For LibroQ, the bigger difference was the database. A popular setup for Next.js apps is to pair Vercel for hosting with [Supabase](https://vercel.com/marketplace/supabase) for Postgres and authentication. With Amplify, managed Postgres, authentication and the Data API were already included in the [free Basic plan](https://aws.amazon.com/amplify/pricing/).

## Signing in with an email code

One detail I cared about was what happens when you're halfway through a review, decide to save the book and realize you're signed out. I wanted you to be able to enter your email, type in the code from your inbox and get back to the review with the book already in your library.

I enabled [passwordless sign-in](https://docs.aws.amazon.com/amplify/latest/userguide/backend-auth-passwordless.html) with the `emailOtp` plugin. Here's the entire auth configuration from LibroQ's `amplify.jsonc`.

```json
{
  "backend": {
    "auth": {
      "appName": "LibroQ",
      "emailAndPassword": {
        "enabled": false
      },
      "plugins": {
        "emailOtp": {
          "enabled": true,
          "disableSignUp": true,
          "otpLength": 8,
          "expiresIn": 600
        }
      }
    }
  }
}
```

I chose an eight-digit code that expires after ten minutes (`600` seconds). I set `disableSignUp` to `true` because I wanted to keep LibroQ invite-only. Readers who already have an account can sign in with a code, but entering a new email address won’t create an account.

When one of those readers requests a code, Amplify generates it and sends the email. When they enter it, LibroQ sends it back to Amplify for verification and gets a session cookie in return.

That left me with the part specific to LibroQ. I had to remember which book you wanted to save and finish saving it once you signed in. For the deployed app, I could leave email delivery and code expiration to Amplify.

## How many times do I need to look up the same book?

Say I search for *Dune* and open a particular edition. A few minutes later you enter the ISBN on the back of your copy. If it's the same edition, LibroQ already knows the answer, even though our searches look nothing alike.

LibroQ gets book data from [Open Library](https://openlibrary.org/). Keeping the last few responses in memory helps when two people type the same thing. It doesn't do much for that ISBN lookup, and everything disappears when the server restarts.

I already had Postgres for the app, so I used it for the catalog too. Here's how a search works.

1. **Check memory.** Each server process keeps up to 100 recent lookups for 15 minutes.
2. **Ask Postgres.** We store works, editions and their ISBNs separately from search results. A cached page is an ordered list of edition IDs. That lets us find an edition again by ISBN even if we originally found it by title.
3. **Fill in the gaps.** If we don't have a fresh page for a title search, LibroQ can show matches from its own catalog while it asks Open Library for more.

A search page stays fresh for a week. An empty result gets just one day. I don't want to keep asking Open Library the same question, but I also don't want a failed search to hide a newly added book for a week.

## Giving the server access to the cache

I wanted anyone to be able to search for books without signing in. The challenge was keeping the search public while making sure only the LibroQ server could read from and write to the shared cache. Otherwise, someone could bypass the application and manipulate the search results for everyone else.

The Next.js server calls a Postgres function called `libroq_catalog` through Amplify's Data API. The function handles three operations, `lookup`, `detail` and `save`. It checks a server-side secret against a stored hash and, if it matches, sets a flag for the duration of that transaction.

The row-level security (RLS) policies on the catalog tables check that flag. Here's the one on the search cache.

```sql
create policy server_only on libroq.search_cache
  to anon
  using (current_setting('libroq.catalog_verified', true) = 'true');
```

The function runs with the caller's permissions, so those policies still apply. The secret stays on the server. And the cache only holds public book data. We apply each reader's preferences afterwards.

My favorite test was restarting Next.js. With a simulated Open Library provider and a populated local Postgres database, I ran six requests covering searches, book details and ISBN lookups. **Zero calls to the provider.** I still need to measure how often that happens with real traffic.

## Would I use Amplify again?

Yes. Vercel is still a very easy choice for a Next.js app, especially if all I need is a URL for every pull request. For LibroQ, I got the site on my domain, a separate place to test changes and a persistent catalog cache without setting up another service.

The one limit I'd keep an eye on is what happens when you use up a monthly allowance. On Basic, [the affected resource pauses until the next month](https://aws.amazon.com/amplify/pricing/). I'm comfortable with that for a Christmas project.

If you’re looking for an alternative to Vercel, or just curious to try something new, I hope my experience with LibroQ gives you a good sense of what you can do with Amplify’s free plan.

And if you’d like to join [LibroQ](https://libroq.com), DM me on [LinkedIn](https://www.linkedin.com/in/{{ site.footer-links.linkedin }}) or [X](https://x.com/{{ site.footer-links.twitter }}), or [write me an email](mailto:{{ site.footer-links.email }}). I’ll send you an invite!
