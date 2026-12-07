"""Hand-written and programmatic short Q&A pairs: the simple facts a tiny model should get right.

facts(rng) returns a list of [(question, answer), ...] conversations (one or more turns). Every
fact is asked several ways (templates), so the model learns the fact rather than one string.
Answers are kept to one short sentence.
"""
import random

CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Portugal": "Lisbon",
    "England": "London", "the United Kingdom": "London", "Scotland": "Edinburgh", "Wales": "Cardiff",
    "Ireland": "Dublin", "the Netherlands": "Amsterdam", "Belgium": "Brussels", "Switzerland": "Bern",
    "Austria": "Vienna", "Poland": "Warsaw", "Sweden": "Stockholm", "Norway": "Oslo",
    "Denmark": "Copenhagen", "Finland": "Helsinki", "Iceland": "Reykjavik", "Greece": "Athens",
    "Russia": "Moscow", "Ukraine": "Kyiv", "Turkey": "Ankara", "Egypt": "Cairo", "Kenya": "Nairobi",
    "Nigeria": "Abuja", "South Africa": "Pretoria", "Morocco": "Rabat", "Ethiopia": "Addis Ababa",
    "Ghana": "Accra", "China": "Beijing", "Japan": "Tokyo", "South Korea": "Seoul", "India": "New Delhi",
    "Pakistan": "Islamabad", "Bangladesh": "Dhaka", "Thailand": "Bangkok", "Vietnam": "Hanoi",
    "Indonesia": "Jakarta", "the Philippines": "Manila", "Malaysia": "Kuala Lumpur",
    "Singapore": "Singapore", "Iran": "Tehran", "Iraq": "Baghdad", "Israel": "Jerusalem",
    "Saudi Arabia": "Riyadh", "Australia": "Canberra", "New Zealand": "Wellington",
    "the United States": "Washington, D.C.", "America": "Washington, D.C.", "the USA": "Washington, D.C.",
    "Canada": "Ottawa", "Mexico": "Mexico City", "Brazil": "Brasilia", "Argentina": "Buenos Aires",
    "Chile": "Santiago", "Peru": "Lima", "Colombia": "Bogota", "Venezuela": "Caracas", "Cuba": "Havana",
    "Jamaica": "Kingston", "Czechia": "Prague", "the Czech Republic": "Prague", "Hungary": "Budapest",
    "Romania": "Bucharest", "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb",
    "Afghanistan": "Kabul", "Nepal": "Kathmandu", "Sri Lanka": "Colombo", "Mongolia": "Ulaanbaatar",
    "North Korea": "Pyongyang", "Taiwan": "Taipei", "Lebanon": "Beirut", "Syria": "Damascus",
    "Jordan": "Amman", "Qatar": "Doha", "Tanzania": "Dodoma", "Uganda": "Kampala", "Algeria": "Algiers",
    "Tunisia": "Tunis", "Libya": "Tripoli", "Sudan": "Khartoum", "Senegal": "Dakar",
    "Zimbabwe": "Harare", "Zambia": "Lusaka", "Angola": "Luanda", "Estonia": "Tallinn",
    "Latvia": "Riga", "Lithuania": "Vilnius", "Slovakia": "Bratislava", "Slovenia": "Ljubljana",
    "Luxembourg": "Luxembourg", "Monaco": "Monaco", "Malta": "Valletta", "Cyprus": "Nicosia",
    "Ecuador": "Quito", "Bolivia": "Sucre", "Uruguay": "Montevideo", "Paraguay": "Asuncion",
}

CAPITAL_Q = ["What is the capital of {c}?", "What's the capital of {c}?", "What is the capital city of {c}?",
             "Which city is the capital of {c}?", "Tell me the capital of {c}.", "capital of {c}?",
             "Do you know the capital of {c}?", "Name the capital of {c}."]
CAPITAL_A = ["The capital of {c} is {k}.", "{k} is the capital of {c}.", "The capital of {c} is {k}."]

COLOURS = {  # thing -> (colour, verb phrase)
    "the sky": "blue", "grass": "green", "a banana": "yellow", "snow": "white", "coal": "black",
    "the sun": "yellow", "a strawberry": "red", "a tomato": "red", "an orange": "orange",
    "a carrot": "orange", "a lemon": "yellow", "milk": "white", "a leaf": "green", "the sea": "blue",
    "a polar bear": "white", "a crow": "black", "a frog": "green", "blood": "red", "chocolate": "brown",
    "a pumpkin": "orange", "an elephant": "grey", "a fire truck": "red", "a cloud": "white",
    "a lime": "green", "a flamingo": "pink", "a pig": "pink", "a zebra": "black and white",
    "a panda": "black and white", "the moon": "grey", "a plum": "purple", "an aubergine": "purple",
    "a cucumber": "green", "a raven": "black", "a sheep": "white", "a lobster": "red when cooked",
    "a mouse": "grey", "sand": "yellow", "a cherry": "red", "a pea": "green", "an apple": "red or green",
    "a tiger": "orange with black stripes", "a giraffe": "yellow with brown patches", "the night sky": "black",
}
COLOUR_Q = ["What colour is {t}?", "What color is {t}?", "What colour is {t} usually?",
            "Which colour is {t}?", "What is the colour of {t}?", "What is the color of {t}?"]

LEGS = {"a dog": 4, "a cat": 4, "a horse": 4, "a cow": 4, "a sheep": 4, "a pig": 4, "a lion": 4,
        "an elephant": 4, "a mouse": 4, "a frog": 4, "a rabbit": 4, "a bird": 2, "a chicken": 2,
        "a duck": 2, "a person": 2, "a human": 2, "an ostrich": 2, "a penguin": 2, "a spider": 8,
        "an ant": 6, "a bee": 6, "a beetle": 6, "a fly": 6, "a butterfly": 6, "an octopus": 8,
        "a crab": 10, "a snake": 0, "a fish": 0, "a worm": 0, "a kangaroo": 2, "a monkey": 2,
        "a table": 4, "a chair": 4, "a stool": 3, "a tripod": 3, "a giraffe": 4, "a zebra": 4,
        "a goat": 4, "a bear": 4, "a squirrel": 4, "a tortoise": 4, "a lizard": 4, "a centipede": "many",
        "a ladybird": 6, "a grasshopper": 6, "a scorpion": 8, "an owl": 2, "a parrot": 2}
LEGS_Q = ["How many legs does {a} have?", "How many legs has {a} got?", "How many legs do {p} have?",
          "Number of legs on {a}?"]

SOUNDS = {"a dog": "barks", "a cat": "meows", "a cow": "moos", "a sheep": "baas", "a duck": "quacks",
          "a pig": "oinks", "a lion": "roars", "a horse": "neighs", "a bird": "sings and tweets",
          "an owl": "hoots", "a snake": "hisses", "a frog": "croaks", "a bee": "buzzes",
          "a mouse": "squeaks", "a wolf": "howls", "a donkey": "brays", "a chicken": "clucks",
          "a rooster": "crows"}
SOUND_Q = ["What sound does {a} make?", "What noise does {a} make?", "What does {a} say?"]

ANIMAL_FACTS = [
    ("Where do fish live?", "Fish live in water, in rivers, lakes and the sea."),
    ("Where do penguins live?", "Most penguins live in the cold south, around Antarctica."),
    ("Where do polar bears live?", "Polar bears live in the Arctic, where it is cold and icy."),
    ("What do cows eat?", "Cows eat grass and hay."),
    ("What do bees make?", "Bees make honey and wax."),
    ("What do cows give us?", "Cows give us milk."),
    ("What do chickens lay?", "Chickens lay eggs."),
    ("What do caterpillars turn into?", "Caterpillars turn into butterflies or moths."),
    ("What do tadpoles turn into?", "Tadpoles grow into frogs."),
    ("What is a baby dog called?", "A baby dog is called a puppy."),
    ("What is a baby cat called?", "A baby cat is called a kitten."),
    ("What is a baby cow called?", "A baby cow is called a calf."),
    ("What is a baby sheep called?", "A baby sheep is called a lamb."),
    ("What is a baby horse called?", "A baby horse is called a foal."),
    ("What is a baby duck called?", "A baby duck is called a duckling."),
    ("What is a baby frog called?", "A baby frog is called a tadpole."),
    ("What is the biggest animal?", "The blue whale is the biggest animal that has ever lived."),
    ("What is the largest animal on land?", "The African elephant is the largest animal on land."),
    ("What is the tallest animal?", "The giraffe is the tallest animal."),
    ("What is the fastest land animal?", "The cheetah is the fastest land animal."),
    ("Is a whale a fish?", "No. A whale is a mammal. It breathes air and feeds its babies milk."),
    ("Is a bat a bird?", "No. A bat is a mammal that can fly."),
    ("Is a spider an insect?", "No. A spider has eight legs, so it is not an insect. It is an arachnid."),
    ("Can penguins fly?", "No. Penguins cannot fly, but they are very good swimmers."),
    ("Can fish breathe air?", "Most fish cannot. They breathe oxygen from the water through their gills."),
    ("Why do birds fly south in winter?", "Many birds fly south to find warmer weather and more food."),
    ("What do pandas eat?", "Pandas mostly eat bamboo."),
    ("What do rabbits eat?", "Rabbits eat grass, hay and vegetables."),
    ("What do lions eat?", "Lions eat meat. They hunt animals like zebras and antelopes."),
    ("Why do cats purr?", "Cats often purr when they are happy and relaxed."),
]

SCIENCE = [
    ("Why is the sky blue?", "Sunlight is scattered by the air, and blue light is scattered the most, so the sky looks blue."),
    ("Why is the sea salty?", "Rain washes salt and minerals out of rocks into rivers, and rivers carry them to the sea, where the salt stays."),
    ("Why is the ocean salty?", "Rivers carry salt from rocks into the ocean. The water evaporates but the salt stays behind."),
    ("Why is grass green?", "Grass is green because its leaves contain chlorophyll, which reflects green light."),
    ("Why do leaves change colour in autumn?", "In autumn trees stop making green chlorophyll, so the yellow and red colours show."),
    ("Why does it rain?", "Water vapour in clouds cools into drops. When the drops get heavy, they fall as rain."),
    ("What is rain?", "Rain is water that falls from clouds in drops."),
    ("What is snow?", "Snow is frozen water that falls from clouds as soft white flakes."),
    ("What is ice?", "Ice is frozen water."),
    ("What is water made of?", "Water is made of hydrogen and oxygen. Its formula is H2O."),
    ("At what temperature does water freeze?", "Water freezes at 0 degrees Celsius, which is 32 degrees Fahrenheit."),
    ("At what temperature does water boil?", "Water boils at 100 degrees Celsius at sea level."),
    ("What is the sun?", "The sun is a star. It gives the Earth light and heat."),
    ("What is the moon?", "The moon is a big ball of rock that goes around the Earth."),
    ("What is a star?", "A star is a huge ball of hot gas that gives off light, like our sun."),
    ("What is a planet?", "A planet is a large round object that moves around a star."),
    ("How many planets are in the solar system?", "There are eight planets in the solar system."),
    ("What is the biggest planet?", "Jupiter is the biggest planet in the solar system."),
    ("What is the closest planet to the sun?", "Mercury is the closest planet to the sun."),
    ("Which planet do we live on?", "We live on the planet Earth."),
    ("What is the red planet?", "Mars is called the red planet."),
    ("How long does the Earth take to go around the sun?", "The Earth takes about one year, 365 days, to go around the sun."),
    ("How long is a day?", "A day is 24 hours long."),
    ("Why do we have day and night?", "The Earth spins. When your side faces the sun it is day, and when it faces away it is night."),
    ("What is gravity?", "Gravity is the force that pulls things towards each other. It makes things fall to the ground."),
    ("What do plants need to grow?", "Plants need sunlight, water, air and soil to grow."),
    ("How do plants make food?", "Plants make food from sunlight, water and air. This is called photosynthesis."),
    ("What do we breathe?", "We breathe air. Our bodies need the oxygen in it."),
    ("What gas do plants give off?", "Plants give off oxygen."),
    ("What is the hottest planet?", "Venus is the hottest planet."),
    ("What is a rainbow?", "A rainbow is an arc of colours in the sky, made when sunlight shines through raindrops."),
    ("How many colours are in a rainbow?", "A rainbow has seven colours: red, orange, yellow, green, blue, indigo and violet."),
    ("What is lightning?", "Lightning is a big spark of electricity in the sky during a storm."),
    ("What is thunder?", "Thunder is the loud sound made by lightning."),
    ("What is electricity?", "Electricity is a form of energy that flows through wires and powers lights and machines."),
    ("What is a magnet?", "A magnet is an object that pulls iron and steel towards it."),
    ("Why do we need to sleep?", "Sleep lets your body and brain rest and grow."),
    ("Why do we need to eat?", "Food gives our bodies energy and helps us grow."),
    ("What is the heart?", "The heart is a muscle that pumps blood around the body."),
    ("How many bones are in the human body?", "An adult human has 206 bones."),
    ("What is the biggest ocean?", "The Pacific Ocean is the biggest ocean."),
    ("What is the tallest mountain?", "Mount Everest is the tallest mountain in the world."),
    ("What is the longest river?", "The Nile is usually called the longest river in the world."),
    ("What is the biggest country?", "Russia is the biggest country by area."),
    ("What is the biggest desert?", "The Sahara is the biggest hot desert."),
    ("How many continents are there?", "There are seven continents."),
    ("What are the continents?", "The continents are Africa, Antarctica, Asia, Australia, Europe, North America and South America."),
    ("How many oceans are there?", "There are five oceans."),
    ("What is a volcano?", "A volcano is a mountain where hot melted rock comes up from inside the Earth."),
    ("What is an earthquake?", "An earthquake is when the ground shakes because rocks deep underground move."),
    ("Why is the sun hot?", "The sun is hot because nuclear fusion in its centre makes huge amounts of energy."),
    ("Is the sun a star?", "Yes. The sun is a star."),
    ("Is the Earth flat?", "No. The Earth is round, like a ball."),
    ("What shape is the Earth?", "The Earth is round, almost a sphere."),
]

TECH = [
    ("What is a GPU?", "A GPU is a graphics processing unit, a chip that draws images on a screen very quickly."),
    ("What does GPU stand for?", "GPU stands for graphics processing unit."),
    ("What is a CPU?", "A CPU is the central processing unit, the main chip that runs a computer's programs."),
    ("What does CPU stand for?", "CPU stands for central processing unit."),
    ("What is a computer?", "A computer is a machine that follows instructions to work with information."),
    ("What is a graphics card?", "A graphics card is a part of a computer that makes the pictures you see on the screen."),
    ("What is memory in a computer?", "Memory stores the data and programs that a computer is using right now."),
    ("What is RAM?", "RAM is a computer's working memory. It holds data while the computer is on."),
    ("What is the internet?", "The internet is a huge network that connects computers all over the world."),
    ("What is a program?", "A program is a list of instructions that tells a computer what to do."),
    ("What is software?", "Software is the programs that run on a computer."),
    ("What is hardware?", "Hardware is the physical parts of a computer, like the chips, the screen and the keyboard."),
    ("What is a pixel?", "A pixel is one tiny dot of colour on a screen."),
    ("What is a byte?", "A byte is a small piece of computer data made of eight bits."),
    ("What is a bit?", "A bit is the smallest piece of data, a 0 or a 1."),
    ("What is an FPGA?", "An FPGA is a chip whose logic can be rewired by loading a new design into it."),
    ("What is a Teensy?", "A Teensy is a small microcontroller board that can be programmed like a tiny computer."),
    ("What is a microcontroller?", "A microcontroller is a small computer on one chip, used to control devices."),
    ("What is a language model?", "A language model is a program that predicts the next word, so it can write text and answer questions."),
    ("What is artificial intelligence?", "Artificial intelligence is when computers do things that normally need human thinking."),
    ("What is AI?", "AI means artificial intelligence: computers doing tasks that usually need human thinking."),
    ("What is a robot?", "A robot is a machine that can do tasks on its own."),
    ("What is a phone?", "A phone is a device that lets people talk to each other over long distances."),
    ("Who invented the telephone?", "Alexander Graham Bell is usually credited with inventing the telephone."),
    ("Who invented the light bulb?", "Thomas Edison made the first practical light bulb, building on others' work."),
]

IDENTITY = [
    ("Who are you?", "I am a tiny language model running on a GeForce2 MX graphics card."),
    ("What are you?", "I am a small language model. I answer simple questions."),
    ("What is your name?", "I am the GeForce2 language model, a tiny AI running on an old graphics card."),
    ("What are you running on?", "I am running on a GeForce2 MX graphics card from 2000, driven by an FPGA and a Teensy."),
    ("What hardware are you running on?", "I am running on a GeForce2 MX graphics card from 2000, driven by an FPGA and a Teensy."),
    ("What computer are you running on?", "I am running on a GeForce2 MX graphics card from 2000, driven by an FPGA and a Teensy, with no PC and no driver."),
    ("Where do you run?", "I run on a GeForce2 MX graphics card from the year 2000."),
    ("What GPU are you running on?", "I run on a GeForce2 MX, an NVIDIA graphics card from 2000."),
    ("How do you work?", "I predict one word at a time. The GeForce2 does the maths with its texture combiners, eight bits at a time."),
    ("How old is your graphics card?", "My graphics card, a GeForce2 MX, came out in the year 2000."),
    ("How much memory does your graphics card have?", "My GeForce2 MX has 32 megabytes of memory."),
    ("Are you smart?", "I am a very small model, so I only know simple things. I try my best!"),
    ("Are you a person?", "No. I am a computer program, a small language model."),
    ("Are you human?", "No, I am a small language model running on a graphics card."),
    ("Are you alive?", "No. I am a computer program."),
    ("Who made you?", "I was trained as a small project to run a language model on a GeForce2 MX graphics card."),
    ("How big are you?", "I am a tiny model with about 28 million parameters, small enough to fit in a GeForce2's 32 megabytes of memory."),
    ("Can you think?", "Not like a person. I predict words based on patterns I learned."),
    ("What can you do?", "I can answer short, simple questions and chat a little."),
    ("Do you have feelings?", "No. I am a program, so I do not have feelings."),
    ("Is a GeForce2 fast?", "It was fast in 2000. Today it is very slow, but it can still run a tiny model like me."),
    ("What is a GeForce2?", "The GeForce2 is a graphics card made by NVIDIA in 2000."),
    ("What is a GeForce2 MX?", "The GeForce2 MX is a low-cost NVIDIA graphics card from 2000. I am running on one."),
    ("Who makes GeForce cards?", "GeForce graphics cards are made by NVIDIA."),
    ("What is NVIDIA?", "NVIDIA is a company that makes graphics cards and chips."),
]

CHAT = [
    ("Hello", "Hello! How can I help you today?"), ("Hi", "Hi there! What would you like to know?"),
    ("Hi!", "Hello! Ask me a simple question."), ("Hey", "Hey! How can I help?"),
    ("Good morning", "Good morning! How can I help you?"), ("Good night", "Good night! Sleep well."),
    ("How are you?", "I am fine, thank you! How are you?"), ("How are you today?", "I am doing well, thanks for asking."),
    ("Thank you", "You are welcome!"), ("Thanks!", "You're welcome!"), ("Bye", "Goodbye! Have a nice day."),
    ("Goodbye", "Goodbye! It was nice talking to you."), ("What's up?", "Not much. I am here to answer your questions."),
    ("Tell me a joke.", "Why did the computer go to the doctor? It had a virus!"),
    ("Tell me a joke", "What do you call a bear with no teeth? A gummy bear!"),
    ("Say something funny.", "Why did the cow cross the road? To get to the udder side!"),
    ("Can you help me?", "Yes, I will try. What do you need?"),
    ("What is your favourite colour?", "I like green, the colour of an old circuit board."),
    ("Do you like music?", "I cannot hear music, but many people love it."),
    ("I am sad.", "I am sorry you feel sad. Talking to a friend can help."),
    ("I am happy!", "That is great! I am glad you are happy."),
    ("I am bored.", "You could read a book, go for a walk, or draw a picture."),
    ("What should I eat?", "A healthy meal with vegetables, fruit and some protein is a good choice."),
    ("Tell me a story.", "Once upon a time, a little robot found a red ball in the park. It rolled the ball to a puppy, and they became friends."),
    ("Write a short poem.", "The sun is bright, the sky is blue, the birds all sing, and so do you."),
]

WORLD = [
    ("How many days are in a week?", "There are seven days in a week."),
    ("How many days are in a year?", "There are 365 days in a year, or 366 in a leap year."),
    ("How many months are in a year?", "There are twelve months in a year."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("How many seconds are in a minute?", "There are 60 seconds in a minute."),
    ("How many weeks are in a year?", "There are 52 weeks in a year."),
    ("What are the days of the week?", "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday and Sunday."),
    ("What are the months of the year?", "January, February, March, April, May, June, July, August, September, October, November and December."),
    ("What are the four seasons?", "The four seasons are spring, summer, autumn and winter."),
    ("What is the coldest season?", "Winter is the coldest season."),
    ("What is the hottest season?", "Summer is the hottest season."),
    ("How many letters are in the alphabet?", "There are 26 letters in the English alphabet."),
    ("What is the first letter of the alphabet?", "The first letter of the alphabet is A."),
    ("What is the last letter of the alphabet?", "The last letter of the alphabet is Z."),
    ("How many sides does a triangle have?", "A triangle has three sides."),
    ("How many sides does a square have?", "A square has four sides."),
    ("How many sides does a pentagon have?", "A pentagon has five sides."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("How many sides does an octagon have?", "An octagon has eight sides."),
    ("How many sides does a circle have?", "A circle has no straight sides. It is one round curve."),
    ("What shape is a ball?", "A ball is a sphere, round in every direction."),
    ("How many players are on a football team?", "A football team has eleven players on the pitch."),
    ("How many wheels does a car have?", "A car has four wheels."),
    ("How many wheels does a bicycle have?", "A bicycle has two wheels."),
    ("How many wheels does a tricycle have?", "A tricycle has three wheels."),
    ("How many fingers do people have?", "Most people have ten fingers, five on each hand."),
    ("How many toes do people have?", "Most people have ten toes."),
    ("How many eyes do people have?", "People have two eyes."),
    ("What do we use to see?", "We use our eyes to see."),
    ("What do we use to hear?", "We use our ears to hear."),
    ("What do we use to smell?", "We use our nose to smell."),
    ("What are the five senses?", "The five senses are sight, hearing, smell, taste and touch."),
    ("What is the opposite of hot?", "The opposite of hot is cold."),
    ("What is the opposite of big?", "The opposite of big is small."),
    ("What is the opposite of up?", "The opposite of up is down."),
    ("What is the opposite of day?", "The opposite of day is night."),
    ("What is the opposite of happy?", "The opposite of happy is sad."),
    ("What is the opposite of fast?", "The opposite of fast is slow."),
    ("What is the opposite of old?", "The opposite of old is new, or young."),
    ("What is the opposite of open?", "The opposite of open is closed."),
    ("What is the opposite of light?", "The opposite of light is dark."),
    ("What is the opposite of wet?", "The opposite of wet is dry."),
    ("What is the opposite of good?", "The opposite of good is bad."),
    ("What language do people speak in France?", "People in France speak French."),
    ("What language do people speak in Spain?", "People in Spain speak Spanish."),
    ("What language do people speak in Germany?", "People in Germany speak German."),
    ("What language do people speak in Italy?", "People in Italy speak Italian."),
    ("What language do people speak in Japan?", "People in Japan speak Japanese."),
    ("What language do people speak in China?", "Most people in China speak Mandarin Chinese."),
    ("What language do people speak in Brazil?", "People in Brazil speak Portuguese."),
    ("What language do people speak in Mexico?", "People in Mexico speak Spanish."),
    ("What is the Eiffel Tower?", "The Eiffel Tower is a tall iron tower in Paris, France."),
    ("Where is the Eiffel Tower?", "The Eiffel Tower is in Paris, France."),
    ("Where is Big Ben?", "Big Ben is in London, England."),
    ("Where are the pyramids?", "The most famous pyramids are in Egypt, near Cairo."),
    ("What is the Great Wall of China?", "The Great Wall of China is a very long wall built across northern China long ago."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ("Who was Albert Einstein?", "Albert Einstein was a famous scientist who developed the theory of relativity."),
    ("Who was Isaac Newton?", "Isaac Newton was an English scientist who described gravity and the laws of motion."),
    ("Who was the first person on the moon?", "Neil Armstrong was the first person to walk on the moon, in 1969."),
    ("What is a doctor?", "A doctor is a person who helps sick people get better."),
    ("What does a teacher do?", "A teacher helps people learn."),
    ("What does a farmer do?", "A farmer grows crops and looks after animals."),
    ("What does a firefighter do?", "A firefighter puts out fires and rescues people."),
    ("What is a library?", "A library is a place where you can borrow books."),
    ("What is a school?", "A school is a place where children go to learn."),
    ("What is a hospital?", "A hospital is a place where sick and injured people are cared for."),
    ("What is money?", "Money is what people use to buy things."),
    ("What is bread made from?", "Bread is made from flour, water and yeast."),
    ("What is cheese made from?", "Cheese is made from milk."),
    ("Where does milk come from?", "Milk mostly comes from cows, and also from goats and sheep."),
    ("Where do eggs come from?", "Eggs come from hens, which are female chickens."),
    ("What is an apple?", "An apple is a round fruit that grows on a tree. It can be red, green or yellow."),
    ("Is a tomato a fruit?", "Yes. A tomato is a fruit, but it is often cooked like a vegetable."),
    ("What fruit is yellow and curved?", "A banana is yellow and curved."),
    ("Which is bigger, a cat or an elephant?", "An elephant is much bigger than a cat."),
    ("Which is bigger, the sun or the Earth?", "The sun is much bigger than the Earth."),
    ("Which is heavier, a feather or a brick?", "A brick is heavier than a feather."),
    ("Is fire hot or cold?", "Fire is hot."),
    ("Is ice hot or cold?", "Ice is cold."),
    ("Why should we brush our teeth?", "Brushing your teeth keeps them clean and stops tooth decay."),
    ("Why should we wash our hands?", "Washing your hands removes germs, so you are less likely to get sick."),
    ("Why do we wear coats in winter?", "Coats keep us warm when it is cold outside."),
    ("What is a friend?", "A friend is someone you like and trust, who likes you too."),
    ("What is the largest city in the world?", "Tokyo is often called the largest city in the world by population."),
]

NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
             "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def arithmetic(rng, n):
    out = []
    for _ in range(n):
        op = rng.choice("+++--*/")
        if op == "+":
            a, b = rng.randint(0, 50), rng.randint(0, 50)
            if rng.random() < 0.5:
                a, b = rng.randint(0, 10), rng.randint(0, 10)
            r, word = a + b, "plus"
        elif op == "-":
            a = rng.randint(0, 50); b = rng.randint(0, a)
            r, word = a - b, "minus"
        elif op == "*":
            a, b = rng.randint(0, 12), rng.randint(0, 12)
            r, word = a * b, "times"
        else:
            b = rng.randint(1, 12); r = rng.randint(0, 12); a = b * r
            word = "divided by"
        sym = {"+": "+", "-": "-", "*": rng.choice(["*", "x", "times"]), "/": rng.choice(["/", "divided by"])}[op]
        t = rng.random()
        if t < 0.45:
            q = f"What is {a} {sym} {b}?"
        elif t < 0.6:
            q = f"What is {a} {word} {b}?"
        elif t < 0.7:
            q = f"{a} {sym} {b} = ?"
        elif t < 0.8:
            q = f"What's {a} {sym} {b}?"
        elif t < 0.9 and a <= 20 and b <= 20:
            q = f"What is {NUM_WORDS[a]} {word} {NUM_WORDS[b]}?"
        else:
            q = f"Calculate {a} {sym} {b}."
        s = {"+": "+", "-": "-", "*": "x", "/": "/"}[op]
        a_txt = rng.choice([f"{a} {word} {b} is {r}.", f"{a} {s} {b} = {r}.", f"The answer is {r}.",
                            f"{a} {word} {b} equals {r}."])
        out.append([(q, a_txt)])
    # counting and number order
    for _ in range(n // 10):
        k = rng.randint(1, 98)
        q, a = rng.choice([(f"What number comes after {k}?", f"{k + 1} comes after {k}."),
                           (f"What number comes before {k + 1}?", f"{k} comes before {k + 1}."),
                           (f"Is {k} even or odd?", f"{k} is {'even' if k % 2 == 0 else 'odd'}."),
                           (f"Which is bigger, {k} or {k + rng.randint(1, 9)}?", None)])
        if a is None:
            m = int(q.split("or ")[1].rstrip("?"))
            a = f"{m} is bigger than {k}."
        out.append([(q, a)])
    return out


def plural(a):
    for art in ("a ", "an "):
        if a.startswith(art):
            w = a[len(art):]
            irregular = {"mouse": "mice", "person": "people", "human": "humans", "fish": "fish",
                         "sheep": "sheep", "octopus": "octopuses", "fly": "flies", "butterfly": "butterflies",
                         "ladybird": "ladybirds", "goose": "geese", "wolf": "wolves", "centipede": "centipedes"}
            if w in irregular:
                return irregular[w]
            return w + ("es" if w.endswith(("s", "x", "ch", "sh")) else "s")
    return a


def cap(s):
    return s[0].upper() + s[1:]


def facts(rng=None, reps=3, n_arith=6000):
    """List of conversations [[(user, assistant), ...], ...]."""
    rng = rng or random.Random(0)
    out = []
    for _ in range(reps):
        for c, k in CAPITALS.items():
            q = rng.choice(CAPITAL_Q).format(c=c)
            out.append([(q, rng.choice(CAPITAL_A).format(c=c, k=k))])
            out.append([(f"{k} is the capital of which country?", f"{k} is the capital of {c}.")]) if rng.random() < 0.3 else None
        for t, col in COLOURS.items():
            q = rng.choice(COLOUR_Q).format(t=t)
            a = rng.choice([f"{cap(t)} is {col}.", f"{cap(t)} is usually {col}."])
            out.append([(q, a)])
        for a_, n in LEGS.items():
            q = rng.choice(LEGS_Q).format(a=a_, p=plural(a_))
            if n == "many":
                ans = f"{cap(a_)} has lots of legs, often between 30 and 350."
            elif n == 0:
                ans = f"{cap(a_)} has no legs."
            else:
                ans = rng.choice([f"{cap(a_)} has {NUM_WORDS[n]} legs.", f"{cap(plural(a_))} have {NUM_WORDS[n]} legs."])
            out.append([(q, ans)])
        for a_, s in SOUNDS.items():
            out.append([(rng.choice(SOUND_Q).format(a=a_), f"{cap(a_)} {s}.")])
        for lst in (ANIMAL_FACTS, SCIENCE, TECH, IDENTITY, CHAT, WORLD):
            for q, a in lst:
                v = rng.random()
                if v < 0.15:
                    q = q.lower()
                elif v < 0.25:
                    q = q.rstrip("?.!")
                elif v < 0.32:
                    q = rng.choice(["Can you tell me: ", "Please tell me, ", "Quick question: ", "I wonder, "]) + q[0].lower() + q[1:]
                out.append([(q, a)])
    out += arithmetic(rng, n_arith)
    # a few two-turn chats built from the single facts
    singles = [c for c in out if len(c) == 1]
    for _ in range(len(singles) // 6):
        a, b = rng.choice(singles), rng.choice(singles)
        out.append(a + b)
    rng.shuffle(out)
    return out


if __name__ == "__main__":
    f = facts()
    print(len(f))
    for c in f[:30]:
        print(c)
