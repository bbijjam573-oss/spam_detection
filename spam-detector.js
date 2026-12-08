"use strict";

const readline = require("node:readline");

const messages = [
  ["ham", "Hey, are we still meeting for lunch today?"],
  ["ham", "Can you call me when you get home"],
  ["ham", "I will be there in ten minutes"],
  ["ham", "Thanks for helping me with the assignment"],
  ["ham", "The meeting has moved to room four"],
  ["ham", "Please remember to bring your notebook"],
  ["ham", "Are you free to study after class"],
  ["ham", "Mom said dinner is ready"],
  ["ham", "I sent you the notes from today's lecture"],
  ["ham", "See you at the library this evening"],
  ["ham", "Could you pick up some milk on your way"],
  ["ham", "Happy birthday, hope you have a great day"],
  ["ham", "The bus is running a little late"],
  ["ham", "What time does your class finish"],
  ["ham", "I have submitted the project report"],
  ["ham", "Let's watch a movie this weekend"],
  ["ham", "Your appointment is scheduled for Monday"],
  ["ham", "Can you share the lecture slides with me"],
  ["ham", "I am waiting outside the main gate"],
  ["ham", "Don't forget our group presentation tomorrow"],
  ["ham", "Lunch was great, thank you"],
  ["ham", "I will email the document tonight"],
  ["ham", "The train arrives at six thirty"],
  ["ham", "Would you like coffee before class"],
  ["ham", "Please send me the address"],
  ["ham", "We have a quiz in the next lecture"],
  ["ham", "I am going to the grocery store"],
  ["ham", "Good luck with your exam today"],
  ["ham", "Can we reschedule our call for tomorrow"],
  ["ham", "Your book is on my desk"],
  ["ham", "I will meet you near the cafeteria"],
  ["ham", "The assignment deadline is Friday"],
  ["ham", "Thanks, I received your message"],
  ["ham", "Are we still playing football this evening"],
  ["ham", "I need help understanding this chapter"],
  ["ham", "Please let the team know I am running late"],
  ["ham", "Dinner at seven works for me"],
  ["ham", "I left my keys in the classroom"],
  ["ham", "See you tomorrow morning"],
  ["ham", "Could you review my presentation"],
  ["spam", "Congratulations you have won a free prize call now"],
  ["spam", "Claim your cash reward now by clicking this link"],
  ["spam", "You are a winner claim your free gift today"],
  ["spam", "Urgent claim your exclusive bonus offer now"],
  ["spam", "Win a free phone call this number now"],
  ["spam", "Limited time offer get cash back today"],
  ["spam", "Free entry in a competition text WIN now"],
  ["spam", "Congratulations your prize is waiting claim now"],
  ["spam", "Get cheap loans apply today no credit check"],
  ["spam", "You have been selected for a free vacation"],
  ["spam", "Claim your reward before it expires call now"],
  ["spam", "Earn extra cash from home sign up today"],
  ["spam", "Exclusive deal buy now and save money"],
  ["spam", "Free tickets available reply YES to claim"],
  ["spam", "Your account won a bonus prize click here"],
  ["spam", "Act now to receive your free gift"],
  ["spam", "Special offer claim cash instantly today"],
  ["spam", "Winner call now to collect your reward"],
  ["spam", "Get a free entry and win big prizes"],
  ["spam", "Lowest rates guaranteed apply for a loan now"]
];

function tokenize(text) {
  return text.toLowerCase().match(/[a-z0-9']+/g) || [];
}

function train(rows) {
  const classes = ["ham", "spam"];
  const classCounts = Object.fromEntries(classes.map(label => [label, 0]));
  const wordCounts = Object.fromEntries(classes.map(label => [label, new Map()]));
  const totals = Object.fromEntries(classes.map(label => [label, 0]));
  const vocabulary = new Set();

  for (const [label, message] of rows) {
    classCounts[label]++;
    for (const word of tokenize(message)) {
      vocabulary.add(word);
      wordCounts[label].set(word, (wordCounts[label].get(word) || 0) + 1);
      totals[label]++;
    }
  }

  return { classes, classCounts, wordCounts, totals, vocabulary };
}

function predict(model, text) {
  let best = null;
  let bestScore = -Infinity;
  for (const label of model.classes) {
    let score = Math.log(model.classCounts[label] / (model.classCounts.ham + model.classCounts.spam));
    for (const word of tokenize(text)) {
      const count = model.wordCounts[label].get(word) || 0;
      score += Math.log((count + 1) / (model.totals[label] + model.vocabulary.size));
    }
    if (score > bestScore) {
      best = label;
      bestScore = score;
    }
  }
  return best;
}

// Keep the final four examples from each class out of training.
const trainRows = [];
const testRows = [];
for (const label of ["ham", "spam"]) {
  const group = messages.filter(row => row[0] === label);
  trainRows.push(...group.slice(0, -4));
  testRows.push(...group.slice(-4));
}

const model = train(trainRows);
const correct = testRows.filter(([label, message]) => predict(model, message) === label).length;
console.log(`Holdout accuracy: ${(100 * correct / testRows.length).toFixed(1)}% (${correct}/${testRows.length})`);
console.log(`Training messages: ${trainRows.length} | Test messages: ${testRows.length}`);
console.log("Type a message to classify, or type exit to quit.\n");

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
rl.setPrompt("> ");
rl.prompt();
rl.on("line", line => {
  const input = line.trim();
  if (input.toLowerCase() === "exit") {
    rl.close();
    return;
  }
  if (!input) {
    console.log("Please enter a message.");
  } else {
    const result = predict(model, input);
    console.log(result === "spam" ? "Prediction: SPAM" : "Prediction: NOT SPAM");
  }
  rl.prompt();
});
