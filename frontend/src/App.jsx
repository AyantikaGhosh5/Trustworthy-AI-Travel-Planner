
import { useState } from "react";
import "./App.css";

function App() {
  const [destination, setDestination] = useState("");
  const [days, setDays] = useState(3);
  const [budget, setBudget] = useState("");

  return (
    <div className="app">
      <nav className="navbar">
        <h2>✈ TrustTravel AI</h2>
        <div>
          <a href="#home">Home</a>
          <a href="#planner">Plan Trip</a>
          <a href="#about">About</a>
        </div>
      </nav>

      <section className="hero" id="home">
        <p className="tag">YOUR SMART AI TRAVEL COMPANION</p>
        <h1>Explore the World<br />
          <span>Travel Smarter.</span>
        </h1>
        <p>
          Plan your perfect journey with intelligent
          recommendations and personalized itineraries.
        </p>
        <a className="hero-btn" href="#planner">
          Start Planning →
        </a>
      </section>

      <section className="planner" id="planner">
        <h2>Plan Your Next Adventure</h2>
        <p>Tell us about your dream trip.</p>

        <div className="form-grid">
          <label>
            Destination
            <input
              placeholder="Where do you want to go?"
              value={destination}
              onChange={(e) => setDestination(e.target.value)}
            />
          </label>

          <label>
            Number of Days
            <input
              type="number"
              min="1"
              value={days}
              onChange={(e) => setDays(e.target.value)}
            />
          </label>

          <label>
            Travel Budget (₹)
            <input
              type="number"
              placeholder="Enter your budget"
              value={budget}
              onChange={(e) => setBudget(e.target.value)}
            />
          </label>
        </div>

        <button onClick={() =>
          alert(`Destination: ${destination}\nDays: ${days}\nBudget: ₹${budget}`)
        }>
          Generate My Trip →
        </button>
      </section>

      <section className="features" id="about">
        <h2>Why Choose TrustTravel AI?</h2>
        <div className="feature-grid">
          <article>
            <h3>🤖 AI Recommendations</h3>
            <p>Discover destinations based on your preferences.</p>
          </article>
          <article>
            <h3>🗺 Smart Itinerary</h3>
            <p>Organize your journey with a day-wise travel plan.</p>
          </article>
          <article>
            <h3>💰 Budget Planning</h3>
            <p>Keep track of your estimated travel expenses.</p>
          </article>
        </div>
      </section>

      <footer>
        © 2026 TrustTravel AI | Smart Travel Planning
      </footer>
    </div>
  );
}

export default App;
