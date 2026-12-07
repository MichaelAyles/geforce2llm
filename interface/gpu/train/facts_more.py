"""More short Q&A for the fine-tune (and the chat share of pretraining): capitals and continents of
most countries, opposites, animal bodies, simple definitions of animals and things, famous people,
more simple science, and arithmetic generated with exact answers.

more_facts(rng, reps) returns [[(question, answer)], ...] like facts.facts().
"""
import random

# country -> (capital, continent)
COUNTRIES = {
    # Europe
    "France": ("Paris", "Europe"), "Germany": ("Berlin", "Europe"), "Italy": ("Rome", "Europe"),
    "Spain": ("Madrid", "Europe"), "Portugal": ("Lisbon", "Europe"), "England": ("London", "Europe"),
    "the United Kingdom": ("London", "Europe"), "Scotland": ("Edinburgh", "Europe"), "Wales": ("Cardiff", "Europe"),
    "Northern Ireland": ("Belfast", "Europe"), "Ireland": ("Dublin", "Europe"),
    "the Netherlands": ("Amsterdam", "Europe"), "Belgium": ("Brussels", "Europe"), "Switzerland": ("Bern", "Europe"),
    "Austria": ("Vienna", "Europe"), "Poland": ("Warsaw", "Europe"), "Sweden": ("Stockholm", "Europe"),
    "Norway": ("Oslo", "Europe"), "Denmark": ("Copenhagen", "Europe"), "Finland": ("Helsinki", "Europe"),
    "Iceland": ("Reykjavik", "Europe"), "Greece": ("Athens", "Europe"), "Ukraine": ("Kyiv", "Europe"),
    "the Czech Republic": ("Prague", "Europe"), "Hungary": ("Budapest", "Europe"), "Romania": ("Bucharest", "Europe"),
    "Bulgaria": ("Sofia", "Europe"), "Serbia": ("Belgrade", "Europe"), "Croatia": ("Zagreb", "Europe"),
    "Estonia": ("Tallinn", "Europe"), "Latvia": ("Riga", "Europe"), "Lithuania": ("Vilnius", "Europe"),
    "Slovakia": ("Bratislava", "Europe"), "Slovenia": ("Ljubljana", "Europe"), "Luxembourg": ("Luxembourg", "Europe"),
    "Malta": ("Valletta", "Europe"), "Albania": ("Tirana", "Europe"), "Belarus": ("Minsk", "Europe"),
    "Moldova": ("Chisinau", "Europe"), "Bosnia and Herzegovina": ("Sarajevo", "Europe"),
    "North Macedonia": ("Skopje", "Europe"), "Montenegro": ("Podgorica", "Europe"),
    "Liechtenstein": ("Vaduz", "Europe"), "Andorra": ("Andorra la Vella", "Europe"),
    # Asia
    "China": ("Beijing", "Asia"), "Japan": ("Tokyo", "Asia"), "South Korea": ("Seoul", "Asia"),
    "North Korea": ("Pyongyang", "Asia"), "India": ("New Delhi", "Asia"), "Pakistan": ("Islamabad", "Asia"),
    "Bangladesh": ("Dhaka", "Asia"), "Thailand": ("Bangkok", "Asia"), "Vietnam": ("Hanoi", "Asia"),
    "Indonesia": ("Jakarta", "Asia"), "the Philippines": ("Manila", "Asia"), "Malaysia": ("Kuala Lumpur", "Asia"),
    "Singapore": ("Singapore", "Asia"), "Iran": ("Tehran", "Asia"), "Iraq": ("Baghdad", "Asia"),
    "Saudi Arabia": ("Riyadh", "Asia"), "Afghanistan": ("Kabul", "Asia"), "Nepal": ("Kathmandu", "Asia"),
    "Mongolia": ("Ulaanbaatar", "Asia"), "Lebanon": ("Beirut", "Asia"), "Syria": ("Damascus", "Asia"),
    "Jordan": ("Amman", "Asia"), "Qatar": ("Doha", "Asia"), "Kuwait": ("Kuwait City", "Asia"),
    "the United Arab Emirates": ("Abu Dhabi", "Asia"), "Oman": ("Muscat", "Asia"), "Yemen": ("Sanaa", "Asia"),
    "Kazakhstan": ("Astana", "Asia"), "Uzbekistan": ("Tashkent", "Asia"), "Kyrgyzstan": ("Bishkek", "Asia"),
    "Tajikistan": ("Dushanbe", "Asia"), "Turkmenistan": ("Ashgabat", "Asia"), "Cambodia": ("Phnom Penh", "Asia"),
    "Laos": ("Vientiane", "Asia"), "Bhutan": ("Thimphu", "Asia"), "Georgia": ("Tbilisi", "Asia"),
    "Armenia": ("Yerevan", "Asia"), "Azerbaijan": ("Baku", "Asia"), "Turkey": ("Ankara", "Asia"),
    "Myanmar": ("Naypyidaw", "Asia"),
    # Africa
    "Egypt": ("Cairo", "Africa"), "Kenya": ("Nairobi", "Africa"), "Nigeria": ("Abuja", "Africa"),
    "South Africa": ("Pretoria", "Africa"), "Morocco": ("Rabat", "Africa"), "Ethiopia": ("Addis Ababa", "Africa"),
    "Ghana": ("Accra", "Africa"), "Tanzania": ("Dodoma", "Africa"), "Uganda": ("Kampala", "Africa"),
    "Algeria": ("Algiers", "Africa"), "Tunisia": ("Tunis", "Africa"), "Libya": ("Tripoli", "Africa"),
    "Sudan": ("Khartoum", "Africa"), "Senegal": ("Dakar", "Africa"), "Zimbabwe": ("Harare", "Africa"),
    "Zambia": ("Lusaka", "Africa"), "Angola": ("Luanda", "Africa"), "Rwanda": ("Kigali", "Africa"),
    "Mali": ("Bamako", "Africa"), "Niger": ("Niamey", "Africa"), "Cameroon": ("Yaounde", "Africa"),
    "Somalia": ("Mogadishu", "Africa"), "Madagascar": ("Antananarivo", "Africa"), "Mozambique": ("Maputo", "Africa"),
    "Botswana": ("Gaborone", "Africa"), "Namibia": ("Windhoek", "Africa"), "Malawi": ("Lilongwe", "Africa"),
    "Sierra Leone": ("Freetown", "Africa"), "Liberia": ("Monrovia", "Africa"), "Gabon": ("Libreville", "Africa"),
    "the Democratic Republic of the Congo": ("Kinshasa", "Africa"), "Eritrea": ("Asmara", "Africa"),
    "South Sudan": ("Juba", "Africa"), "Mauritania": ("Nouakchott", "Africa"), "Burkina Faso": ("Ouagadougou", "Africa"),
    # Americas
    "the United States": ("Washington, D.C.", "North America"), "America": ("Washington, D.C.", "North America"),
    "the USA": ("Washington, D.C.", "North America"), "Canada": ("Ottawa", "North America"),
    "Mexico": ("Mexico City", "North America"), "Cuba": ("Havana", "North America"),
    "Jamaica": ("Kingston", "North America"), "Guatemala": ("Guatemala City", "North America"),
    "Honduras": ("Tegucigalpa", "North America"), "El Salvador": ("San Salvador", "North America"),
    "Nicaragua": ("Managua", "North America"), "Costa Rica": ("San Jose", "North America"),
    "Panama": ("Panama City", "North America"), "Haiti": ("Port-au-Prince", "North America"),
    "the Dominican Republic": ("Santo Domingo", "North America"), "the Bahamas": ("Nassau", "North America"),
    "Brazil": ("Brasilia", "South America"), "Argentina": ("Buenos Aires", "South America"),
    "Chile": ("Santiago", "South America"), "Peru": ("Lima", "South America"), "Colombia": ("Bogota", "South America"),
    "Venezuela": ("Caracas", "South America"), "Ecuador": ("Quito", "South America"),
    "Uruguay": ("Montevideo", "South America"), "Paraguay": ("Asuncion", "South America"),
    "Guyana": ("Georgetown", "South America"), "Suriname": ("Paramaribo", "South America"),
    # Oceania
    "Australia": ("Canberra", "Oceania"), "New Zealand": ("Wellington", "Oceania"), "Fiji": ("Suva", "Oceania"),
    "Papua New Guinea": ("Port Moresby", "Oceania"), "Samoa": ("Apia", "Oceania"),
}

CAPITAL_Q = ["What is the capital of {c}?", "What's the capital of {c}?", "What is the capital city of {c}?",
             "Which city is the capital of {c}?", "Tell me the capital of {c}.", "capital of {c}?",
             "Do you know the capital of {c}?", "Name the capital of {c}.", "What city is the capital of {c}?",
             "Which city is {c}'s capital?", "What is {c}'s capital?", "Where is the capital of {c}?"]
CAPITAL_A = ["The capital of {c} is {k}.", "{k} is the capital of {c}.", "The capital city of {c} is {k}."]
CONTINENT_Q = ["Which continent is {c} in?", "What continent is {c} in?", "Where is {c}?", "Is {c} in {o}?"]

OPPOSITES = [  # (word, opposite); the first pair for a word wins when reversed
    ("hot", "cold"), ("big", "small"), ("up", "down"), ("day", "night"), ("happy", "sad"), ("fast", "slow"),
    ("open", "closed"), ("light", "dark"), ("wet", "dry"), ("good", "bad"), ("tall", "short"), ("long", "short"),
    ("high", "low"), ("left", "right"), ("in", "out"), ("on", "off"), ("black", "white"), ("hard", "soft"),
    ("heavy", "light"), ("full", "empty"), ("rich", "poor"), ("strong", "weak"), ("early", "late"),
    ("near", "far"), ("loud", "quiet"), ("clean", "dirty"), ("thick", "thin"), ("wide", "narrow"),
    ("deep", "shallow"), ("sweet", "sour"), ("inside", "outside"), ("push", "pull"), ("win", "lose"),
    ("give", "take"), ("buy", "sell"), ("come", "go"), ("start", "finish"), ("first", "last"),
    ("before", "after"), ("above", "below"), ("front", "back"), ("top", "bottom"), ("north", "south"),
    ("east", "west"), ("boy", "girl"), ("man", "woman"), ("king", "queen"), ("brother", "sister"),
    ("father", "mother"), ("yes", "no"), ("true", "false"), ("right", "wrong"), ("easy", "difficult"),
    ("cheap", "expensive"), ("safe", "dangerous"), ("love", "hate"), ("friend", "enemy"), ("laugh", "cry"),
    ("remember", "forget"), ("asleep", "awake"), ("alive", "dead"), ("war", "peace"), ("question", "answer"),
    ("summer", "winter"), ("sunrise", "sunset"), ("smooth", "rough"), ("tight", "loose"), ("always", "never"),
    ("everything", "nothing"), ("more", "less"), ("many", "few"), ("add", "subtract"), ("plus", "minus"),
    ("positive", "negative"), ("odd", "even"), ("entrance", "exit"), ("arrive", "leave"), ("sit", "stand"),
    ("float", "sink"), ("polite", "rude"), ("brave", "scared"), ("kind", "cruel"), ("beautiful", "ugly"),
    ("quick", "slow"), ("warm", "cool"), ("young", "old"), ("old", "new"), ("upstairs", "downstairs"),
    ("noisy", "quiet"), ("hungry", "full"), ("awake", "asleep"), ("sharp", "blunt"), ("over", "under"),
    ("lost", "found"), ("public", "private"), ("past", "future"), ("begin", "end"), ("morning", "evening"),
    ("ancient", "modern"), ("wild", "tame"), ("thin", "thick"), ("fat", "thin"), ("same", "different"),
    ("bright", "dim"), ("fresh", "stale"), ("calm", "angry"), ("clever", "stupid"), ("raw", "cooked"),
    ("mountain", "valley"), ("land", "sea"), ("sun", "moon"), ("asleep", "awake"), ("whisper", "shout"),
    ("teacher", "student"), ("forward", "backward"), ("increase", "decrease"), ("accept", "refuse"),
    ("visible", "invisible"), ("possible", "impossible"), ("happy", "unhappy"), ("lucky", "unlucky"),
]
OPP_FIX = {"short": "The opposite of short is tall, or long.", "old": "The opposite of old is new, or young.",
           "light": "The opposite of light is dark, or heavy.", "thin": "The opposite of thin is thick, or fat.",
           "full": "The opposite of full is empty.", "quiet": "The opposite of quiet is loud.",
           "slow": "The opposite of slow is fast.", "right": "The opposite of right is left, or wrong.",
           "happy": "The opposite of happy is sad.", "cool": "The opposite of cool is warm.",
           "awake": "The opposite of awake is asleep.", "asleep": "The opposite of asleep is awake."}
OPP_Q = ["What is the opposite of {w}?", "What's the opposite of {w}?", "What is the opposite of the word {w}?",
         "Opposite of {w}?", "Tell me the opposite of {w}.", "What word means the opposite of {w}?",
         "Give me the opposite of {w}."]

# body counts: (creature, legs, plural)
LEGS = [("a dog", 4, "dogs"), ("a cat", 4, "cats"), ("a horse", 4, "horses"), ("a cow", 4, "cows"),
        ("a sheep", 4, "sheep"), ("a pig", 4, "pigs"), ("a lion", 4, "lions"), ("a tiger", 4, "tigers"),
        ("an elephant", 4, "elephants"), ("a mouse", 4, "mice"), ("a frog", 4, "frogs"), ("a rabbit", 4, "rabbits"),
        ("a giraffe", 4, "giraffes"), ("a zebra", 4, "zebras"), ("a goat", 4, "goats"), ("a bear", 4, "bears"),
        ("a fox", 4, "foxes"), ("a wolf", 4, "wolves"), ("a deer", 4, "deer"), ("a camel", 4, "camels"),
        ("a crocodile", 4, "crocodiles"), ("a hippo", 4, "hippos"), ("a cheetah", 4, "cheetahs"),
        ("a squirrel", 4, "squirrels"), ("a tortoise", 4, "tortoises"), ("a lizard", 4, "lizards"),
        ("a hamster", 4, "hamsters"), ("a donkey", 4, "donkeys"), ("a rhino", 4, "rhinos"),
        ("a bird", 2, "birds"), ("a chicken", 2, "chickens"), ("a duck", 2, "ducks"), ("a person", 2, "people"),
        ("a human", 2, "humans"), ("an ostrich", 2, "ostriches"), ("a penguin", 2, "penguins"),
        ("a kangaroo", 2, "kangaroos"), ("an owl", 2, "owls"), ("a parrot", 2, "parrots"), ("an eagle", 2, "eagles"),
        ("a swan", 2, "swans"), ("a goose", 2, "geese"), ("a pigeon", 2, "pigeons"), ("a flamingo", 2, "flamingos"),
        ("a man", 2, "men"), ("a woman", 2, "women"), ("a child", 2, "children"),
        ("a spider", 8, "spiders"), ("a scorpion", 8, "scorpions"), ("a tick", 8, "ticks"),
        ("an ant", 6, "ants"), ("a bee", 6, "bees"), ("a beetle", 6, "beetles"), ("a fly", 6, "flies"),
        ("a butterfly", 6, "butterflies"), ("a ladybird", 6, "ladybirds"), ("a grasshopper", 6, "grasshoppers"),
        ("a mosquito", 6, "mosquitoes"), ("a cockroach", 6, "cockroaches"), ("a dragonfly", 6, "dragonflies"),
        ("an insect", 6, "insects"), ("a crab", 10, "crabs"), ("a lobster", 10, "lobsters"),
        ("a snake", 0, "snakes"), ("a fish", 0, "fish"), ("a worm", 0, "worms"), ("a whale", 0, "whales"),
        ("a dolphin", 0, "dolphins"), ("a shark", 0, "sharks"), ("a snail", 0, "snails"), ("a slug", 0, "slugs"),
        ("a jellyfish", 0, "jellyfish"),
        ("a table", 4, "tables"), ("a chair", 4, "chairs"), ("a stool", 3, "stools"), ("a tripod", 3, "tripods")]
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
             "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]

ANIMALS = [  # (name, plural, one-sentence description)
    ("a dog", "dogs", "A dog is a friendly animal with four legs and a tail. Many people keep dogs as pets."),
    ("a cat", "cats", "A cat is a small furry animal with whiskers and sharp claws. Many people keep cats as pets."),
    ("an elephant", "elephants", "An elephant is a very large grey animal with big ears, a long trunk and tusks. It lives in Africa and Asia."),
    ("a lion", "lions", "A lion is a big wild cat that lives in Africa. The male lion has a large mane."),
    ("a tiger", "tigers", "A tiger is a big wild cat with orange fur and black stripes. It lives in Asia."),
    ("a giraffe", "giraffes", "A giraffe is a very tall African animal with a long neck and long legs."),
    ("a zebra", "zebras", "A zebra is an African animal like a horse, with black and white stripes."),
    ("a horse", "horses", "A horse is a large, strong animal with four legs and hooves. People ride horses."),
    ("a cow", "cows", "A cow is a large farm animal that eats grass and gives us milk."),
    ("a sheep", "sheep", "A sheep is a farm animal with a thick woolly coat. We get wool from sheep."),
    ("a pig", "pigs", "A pig is a pink or brown farm animal with a flat nose called a snout."),
    ("a chicken", "chickens", "A chicken is a farm bird that lays eggs."),
    ("a duck", "ducks", "A duck is a bird that swims on water and quacks. It has webbed feet and a flat bill."),
    ("a penguin", "penguins", "A penguin is a black and white bird that cannot fly. It swims very well and lives in cold places."),
    ("a whale", "whales", "A whale is a very large animal that lives in the sea. It is a mammal and breathes air."),
    ("a dolphin", "dolphins", "A dolphin is a clever sea mammal. It breathes air through a hole on its head."),
    ("a shark", "sharks", "A shark is a large fish with sharp teeth that lives in the sea."),
    ("a snake", "snakes", "A snake is a long reptile with no legs. Some snakes are poisonous."),
    ("a frog", "frogs", "A frog is a small animal that lives near water. It has long back legs for jumping."),
    ("a bee", "bees", "A bee is a flying insect that makes honey and helps flowers grow by carrying pollen."),
    ("a butterfly", "butterflies", "A butterfly is an insect with large, colourful wings."),
    ("a spider", "spiders", "A spider is a small animal with eight legs. Many spiders spin webs to catch insects."),
    ("an ant", "ants", "An ant is a tiny insect with six legs. Ants live together in large groups called colonies."),
    ("a monkey", "monkeys", "A monkey is a clever animal that lives in trees. It has long arms and often a long tail."),
    ("a bear", "bears", "A bear is a large, heavy animal with thick fur. Bears eat plants, fish and meat."),
    ("a rabbit", "rabbits", "A rabbit is a small furry animal with long ears and a short fluffy tail."),
    ("a mouse", "mice", "A mouse is a small animal with a long thin tail and a pointed nose."),
    ("an owl", "owls", "An owl is a bird that hunts at night. It has big eyes and can turn its head a long way."),
    ("an eagle", "eagles", "An eagle is a large bird of prey with sharp eyes and strong claws."),
    ("a camel", "camels", "A camel is a large animal that lives in the desert. It has one or two humps on its back."),
    ("a kangaroo", "kangaroos", "A kangaroo is an Australian animal that hops on its strong back legs. Mothers carry babies in a pouch."),
    ("a crocodile", "crocodiles", "A crocodile is a large reptile with strong jaws and sharp teeth. It lives in rivers in hot countries."),
    ("a polar bear", "polar bears", "A polar bear is a large white bear that lives in the icy Arctic."),
    ("a panda", "pandas", "A panda is a black and white bear from China that eats bamboo."),
    ("a wolf", "wolves", "A wolf is a wild animal like a large dog. Wolves live and hunt in groups called packs."),
    ("a fox", "foxes", "A fox is a wild animal like a small dog, with red fur and a bushy tail."),
    ("an octopus", "octopuses", "An octopus is a soft sea animal with eight long arms."),
    ("a dinosaur", "dinosaurs", "A dinosaur is a reptile that lived millions of years ago. Dinosaurs are now extinct."),
    ("a bat", "bats", "A bat is a small mammal that can fly. It comes out at night."),
    ("a hippo", "hippos", "A hippo is a very large, heavy African animal that spends much of the day in water."),
    ("a gorilla", "gorillas", "A gorilla is the largest ape. It lives in the forests of Africa."),
    ("a parrot", "parrots", "A parrot is a colourful bird that can copy sounds and words."),
    ("a tortoise", "tortoises", "A tortoise is a slow reptile that lives on land and carries a hard shell."),
    ("a squirrel", "squirrels", "A squirrel is a small animal with a bushy tail that lives in trees and eats nuts."),
    ("a goat", "goats", "A goat is a farm animal with horns. Goats give milk and are good climbers."),
    ("a cheetah", "cheetahs", "A cheetah is a wild cat with spots. It is the fastest animal on land."),
]
ANIMAL_Q = ["What is {a}?", "What is {a}?", "Tell me about {p}.", "Describe {a}.", "What are {p}?",
            "What do you know about {p}?", "Can you tell me what {a} is?"]

THINGS = [  # (question subject, answer)
    ("the Moon", "The Moon is a ball of rock that goes around the Earth. It is made of rock and dust."),
    ("the Sun", "The Sun is a star, a huge ball of hot gas. It gives the Earth light and heat."),
    ("the Earth", "The Earth is the planet we live on. It is the third planet from the Sun."),
    ("Mars", "Mars is the fourth planet from the Sun. It is called the red planet."),
    ("Jupiter", "Jupiter is the biggest planet in the solar system. It is a giant ball of gas."),
    ("Saturn", "Saturn is a giant planet with beautiful rings made of ice and rock."),
    ("a tree", "A tree is a tall plant with a wooden trunk, branches and leaves."),
    ("a flower", "A flower is the colourful part of a plant that makes seeds."),
    ("a mountain", "A mountain is a very high hill with steep sides."),
    ("a river", "A river is a large stream of water that flows into the sea or a lake."),
    ("an ocean", "An ocean is a huge area of salt water. Oceans cover most of the Earth."),
    ("an island", "An island is a piece of land with water all around it."),
    ("a desert", "A desert is a very dry place where it hardly ever rains."),
    ("a forest", "A forest is a large area covered with trees."),
    ("a city", "A city is a large town where many people live and work."),
    ("a country", "A country is a land with its own government, like France or Japan."),
    ("a book", "A book is a set of printed pages fixed together, with words or pictures to read."),
    ("a car", "A car is a vehicle with four wheels and an engine that carries people on roads."),
    ("a bicycle", "A bicycle is a vehicle with two wheels that you ride by pushing the pedals."),
    ("a train", "A train is a line of carriages pulled by an engine along a railway."),
    ("an aeroplane", "An aeroplane is a machine with wings and engines that flies through the air."),
    ("a ship", "A ship is a large boat that carries people or goods across the sea."),
    ("a house", "A house is a building where people live."),
    ("a clock", "A clock is a machine that shows the time."),
    ("a camera", "A camera is a device that takes photographs."),
    ("a television", "A television is a machine that shows moving pictures and sound."),
    ("a keyboard", "A keyboard is a set of keys you press to type letters into a computer."),
    ("a screen", "A screen is the flat part of a computer, phone or television that shows pictures."),
    ("a battery", "A battery stores electricity and gives power to things like torches and phones."),
    ("a telescope", "A telescope is a tool that makes faraway things like stars look bigger and closer."),
    ("a microscope", "A microscope is a tool that makes very small things look much bigger."),
    ("a thermometer", "A thermometer is a tool that measures temperature."),
    ("a map", "A map is a drawing that shows where places are."),
    ("a calendar", "A calendar shows the days, weeks and months of the year."),
    ("an orange", "An orange is a round, juicy fruit with a thick orange skin."),
    ("a banana", "A banana is a long, curved fruit with a yellow skin."),
    ("a strawberry", "A strawberry is a small, sweet red fruit with tiny seeds on its skin."),
    ("a carrot", "A carrot is a long orange vegetable that grows under the ground."),
    ("a potato", "A potato is a vegetable that grows under the ground. It can be boiled, baked or fried."),
    ("rice", "Rice is a small grain that grows in wet fields. Many people eat it every day."),
    ("honey", "Honey is a sweet, sticky food made by bees from the nectar of flowers."),
    ("chocolate", "Chocolate is a sweet food made from the seeds of the cacao tree."),
    ("a vegetable", "A vegetable is a plant or part of a plant that we eat, like a carrot or a pea."),
    ("a fruit", "A fruit is the sweet part of a plant that holds the seeds, like an apple or a banana."),
    ("a mammal", "A mammal is a warm-blooded animal with hair or fur that feeds its babies milk."),
    ("a reptile", "A reptile is a cold-blooded animal with scaly skin, like a snake, lizard or crocodile."),
    ("an insect", "An insect is a small animal with six legs and three body parts, like an ant or a bee."),
    ("a bird", "A bird is an animal with feathers, wings and a beak. Most birds can fly."),
    ("a fish", "A fish is an animal that lives in water, breathes through gills and swims with fins."),
    ("an amphibian", "An amphibian is an animal that lives both in water and on land, like a frog."),
    ("a planet", "A planet is a large round object that moves around a star."),
    ("a comet", "A comet is a ball of ice and dust that travels around the Sun and has a long glowing tail."),
    ("a galaxy", "A galaxy is a huge group of billions of stars. We live in the Milky Way galaxy."),
    ("the Milky Way", "The Milky Way is the galaxy that our solar system is part of."),
    ("an astronaut", "An astronaut is a person who travels into space."),
    ("a pilot", "A pilot is a person who flies an aeroplane."),
    ("a dentist", "A dentist is a doctor who looks after people's teeth."),
    ("a nurse", "A nurse is a person who cares for sick and injured people."),
    ("a scientist", "A scientist is a person who studies the world by doing experiments."),
    ("a chef", "A chef is a person who cooks food in a restaurant."),
    ("a dinosaur", "A dinosaur is a reptile that lived millions of years ago. Dinosaurs are now extinct."),
]
THING_Q = ["What is {t}?", "Tell me about {t}.", "Can you explain what {t} is?", "Describe {t}."]

PEOPLE = [
    ("William Shakespeare", "William Shakespeare was an English writer of plays and poems. He wrote Romeo and Juliet and Hamlet."),
    ("Albert Einstein", "Albert Einstein was a famous scientist who developed the theory of relativity."),
    ("Isaac Newton", "Isaac Newton was an English scientist who described gravity and the laws of motion."),
    ("Charles Darwin", "Charles Darwin was an English scientist who explained how living things change over time by evolution."),
    ("Wolfgang Amadeus Mozart", "Mozart was an Austrian composer who wrote beautiful music in the 1700s."),
    ("Mozart", "Mozart was an Austrian composer who wrote beautiful music in the 1700s."),
    ("Ludwig van Beethoven", "Beethoven was a German composer. He kept writing music even after he became deaf."),
    ("Beethoven", "Beethoven was a German composer. He kept writing music even after he became deaf."),
    ("Napoleon", "Napoleon Bonaparte was a French general and emperor who conquered much of Europe."),
    ("Julius Caesar", "Julius Caesar was a famous leader of ancient Rome."),
    ("Cleopatra", "Cleopatra was the last queen of ancient Egypt."),
    ("Leonardo da Vinci", "Leonardo da Vinci was an Italian artist and inventor. He painted the Mona Lisa."),
    ("Michelangelo", "Michelangelo was an Italian artist who painted the ceiling of the Sistine Chapel."),
    ("Galileo", "Galileo was an Italian scientist who used a telescope to study the planets and stars."),
    ("Marie Curie", "Marie Curie was a scientist who studied radioactivity. She won two Nobel Prizes."),
    ("Charles Dickens", "Charles Dickens was an English writer of novels such as Oliver Twist."),
    ("Abraham Lincoln", "Abraham Lincoln was the 16th president of the United States. He ended slavery in America."),
    ("George Washington", "George Washington was the first president of the United States."),
    ("Martin Luther King", "Martin Luther King Jr. was an American leader who fought for equal rights for black people."),
    ("Nelson Mandela", "Nelson Mandela was the first black president of South Africa. He fought against apartheid."),
    ("Mahatma Gandhi", "Mahatma Gandhi was an Indian leader who used peaceful protest to help India become free."),
    ("Queen Victoria", "Queen Victoria was the queen of the United Kingdom from 1837 to 1901."),
    ("Winston Churchill", "Winston Churchill was the British prime minister during the Second World War."),
    ("Christopher Columbus", "Christopher Columbus was an explorer who sailed across the Atlantic Ocean to the Americas in 1492."),
    ("Neil Armstrong", "Neil Armstrong was an American astronaut and the first person to walk on the Moon."),
    ("Alan Turing", "Alan Turing was an English mathematician and one of the fathers of the computer."),
    ("Ada Lovelace", "Ada Lovelace was an English mathematician who wrote the first computer program."),
    ("Thomas Edison", "Thomas Edison was an American inventor who made the first practical light bulb."),
    ("Nikola Tesla", "Nikola Tesla was an inventor who worked on electricity and electric motors."),
    ("Pablo Picasso", "Pablo Picasso was a Spanish artist, one of the most famous painters of the 1900s."),
    ("Vincent van Gogh", "Vincent van Gogh was a Dutch painter. He painted The Starry Night and Sunflowers."),
    ("Aristotle", "Aristotle was a philosopher of ancient Greece who wrote about science and logic."),
    ("Plato", "Plato was a philosopher of ancient Greece and a student of Socrates."),
    ("Socrates", "Socrates was a philosopher of ancient Greece who taught by asking questions."),
    ("Jane Austen", "Jane Austen was an English writer of novels such as Pride and Prejudice."),
    ("Mark Twain", "Mark Twain was an American writer. He wrote The Adventures of Tom Sawyer."),
    ("Alexander the Great", "Alexander the Great was a king of ancient Macedonia who built a huge empire."),
    ("Florence Nightingale", "Florence Nightingale was an English nurse who made hospitals cleaner and safer."),
    ("Yuri Gagarin", "Yuri Gagarin was a Russian cosmonaut and the first person to travel into space, in 1961."),
    ("Stephen Hawking", "Stephen Hawking was an English scientist who studied black holes and the universe."),
    ("the Wright brothers", "The Wright brothers were two Americans who built and flew the first aeroplane in 1903."),
    ("Johann Sebastian Bach", "Bach was a German composer of the 1700s, famous for his organ and church music."),
    ("Louis Pasteur", "Louis Pasteur was a French scientist who showed that germs cause disease."),
    ("Amelia Earhart", "Amelia Earhart was an American pilot, the first woman to fly alone across the Atlantic Ocean."),
    ("Elvis Presley", "Elvis Presley was an American singer known as the King of Rock and Roll."),
    ("the Beatles", "The Beatles were a famous English pop band from Liverpool in the 1960s."),
    ("Homer", "Homer was an ancient Greek poet who told the stories of the Iliad and the Odyssey."),
    ("Confucius", "Confucius was a Chinese thinker and teacher who lived about 2500 years ago."),
]
PEOPLE_Q = ["Who was {n}?", "Who was {n}?", "Tell me about {n}.", "What is {n} famous for?", "Why is {n} famous?",
            "Who is {n}?"]

SCIENCE_MORE = [
    ("What is photosynthesis?", "Photosynthesis is how plants make their food from sunlight, water and carbon dioxide. They give off oxygen."),
    ("What is the Moon made of?", "The Moon is made of rock and dust."),
    ("What is a cell?", "A cell is the smallest living part of a plant or animal. All living things are made of cells."),
    ("What is an atom?", "An atom is a tiny particle. Everything around us is made of atoms."),
    ("What is oxygen?", "Oxygen is a gas in the air. People and animals need it to breathe."),
    ("What is carbon dioxide?", "Carbon dioxide is a gas that we breathe out. Plants take it in to make food."),
    ("What is evaporation?", "Evaporation is when a liquid, like water, turns into a gas because it is heated."),
    ("What is condensation?", "Condensation is when a gas, like water vapour, cools and turns back into a liquid."),
    ("What are clouds made of?", "Clouds are made of tiny drops of water or bits of ice floating in the air."),
    ("What is friction?", "Friction is a force that slows things down when they rub against each other."),
    ("What is energy?", "Energy is what makes things move, grow, heat up or light up."),
    ("What is sound?", "Sound is a vibration that travels through the air to our ears."),
    ("What is light?", "Light is a kind of energy that lets us see. It travels very fast."),
    ("What travels faster, light or sound?", "Light travels much faster than sound."),
    ("What are the three states of matter?", "The three states of matter are solid, liquid and gas."),
    ("What is a solid?", "A solid keeps its own shape, like a rock or a block of ice."),
    ("What is a liquid?", "A liquid flows and takes the shape of its container, like water or milk."),
    ("What is a gas?", "A gas spreads out to fill any space, like the air around us."),
    ("What happens when ice melts?", "When ice melts, it turns into liquid water."),
    ("What happens when water freezes?", "When water freezes, it turns into ice."),
    ("Why do we have seasons?", "The Earth is tilted, so as it goes around the Sun, each half gets more or less sunlight. That makes the seasons."),
    ("What is the equator?", "The equator is an imaginary line around the middle of the Earth."),
    ("What is the atmosphere?", "The atmosphere is the layer of air around the Earth."),
    ("What is a fossil?", "A fossil is the remains of a plant or animal from long ago, turned to stone."),
    ("What do roots do?", "Roots hold a plant in the ground and take up water from the soil."),
    ("What do leaves do?", "Leaves catch sunlight so the plant can make food."),
    ("What is a seed?", "A seed is the small part of a plant that can grow into a new plant."),
    ("What does the brain do?", "The brain controls the body. We use it to think, feel and remember."),
    ("What do the lungs do?", "The lungs take in air when we breathe, so oxygen can get into the blood."),
    ("What does the stomach do?", "The stomach breaks down the food we eat."),
    ("What does the heart do?", "The heart pumps blood around the body."),
    ("What does blood do?", "Blood carries oxygen and food to every part of the body."),
    ("What are bones for?", "Bones hold the body up, protect the organs and help us move."),
    ("What is a germ?", "A germ is a tiny living thing that can make people ill."),
    ("What is a virus?", "A virus is a tiny germ that can make people ill, like a cold or the flu."),
    ("What is a vaccine?", "A vaccine is a medicine that trains the body to fight a disease."),
    ("What is a predator?", "A predator is an animal that hunts and eats other animals, like a lion."),
    ("What is a herbivore?", "A herbivore is an animal that eats only plants, like a cow or a rabbit."),
    ("What is a carnivore?", "A carnivore is an animal that eats meat, like a lion or a wolf."),
    ("What is an omnivore?", "An omnivore is an animal that eats both plants and meat, like a bear or a person."),
    ("What is the biggest bird?", "The ostrich is the biggest bird."),
    ("What is the smallest bird?", "The bee hummingbird is the smallest bird."),
    ("How many teeth does an adult have?", "An adult usually has 32 teeth."),
    ("What is the speed of light?", "Light travels about 300,000 kilometres every second."),
    ("How far is the Sun from the Earth?", "The Sun is about 150 million kilometres from the Earth."),
    ("What is the closest star to the Earth?", "The Sun is the closest star to the Earth."),
    ("What is a black hole?", "A black hole is a place in space where gravity is so strong that not even light can escape."),
    ("What is metal?", "Metal is a hard, shiny material like iron, copper or gold. Electricity flows through it easily."),
    ("What is glass made from?", "Glass is made by melting sand."),
    ("What is paper made from?", "Paper is made from wood."),
    ("What is wool?", "Wool is the soft hair of sheep, used to make warm clothes."),
    ("What is soil?", "Soil is the top layer of the ground, where plants grow."),
    ("What is a magnet attracted to?", "A magnet attracts things made of iron and steel."),
    ("What is the boiling point of water?", "Water boils at 100 degrees Celsius."),
    ("What is the freezing point of water?", "Water freezes at 0 degrees Celsius."),
    ("Why do things fall down?", "Things fall down because gravity pulls them towards the Earth."),
    ("Why does the Moon shine?", "The Moon does not make its own light. It shines because it reflects light from the Sun."),
    ("What causes the wind?", "Wind is moving air. It blows when air moves from where it is cool to where it is warm."),
    ("What is a food chain?", "A food chain shows who eats whom, for example grass is eaten by a rabbit, and the rabbit by a fox."),
    ("Why do we need water?", "Our bodies are mostly water, and we need to drink it every day to stay alive and healthy."),
    ("What is a hurricane?", "A hurricane is a huge storm with very strong winds and heavy rain."),
    ("What is a tsunami?", "A tsunami is a giant sea wave, usually caused by an earthquake under the sea."),
    ("What is the largest planet?", "Jupiter is the largest planet in the solar system."),
    ("What is the smallest planet?", "Mercury is the smallest planet in the solar system."),
    ("What are the planets in the solar system?", "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune."),
    ("How many moons does the Earth have?", "The Earth has one moon."),
    ("What is the coldest place on Earth?", "Antarctica is the coldest place on Earth."),
    ("What do plants need to make food?", "Plants need sunlight, water and carbon dioxide to make food."),
    ("How do fish breathe?", "Fish breathe through gills, which take oxygen from the water."),
    ("What is a rainforest?", "A rainforest is a thick forest where it rains a lot. Many plants and animals live there."),
    ("What is the largest continent?", "Asia is the largest continent."),
    ("What is the smallest continent?", "Australia is the smallest continent."),
    ("What is the largest country?", "Russia is the largest country in the world."),
    ("Which country has the most people?", "India has the most people, followed closely by China."),
    ("What is the longest river in the world?", "The Nile in Africa is usually called the longest river in the world."),
]

ARMS_WINGS = [
    ("How many arms does an octopus have?", "An octopus has eight arms."),
    ("How many arms does a starfish have?", "Most starfish have five arms."),
    ("How many arms do people have?", "People have two arms."),
    ("How many wings does a bird have?", "A bird has two wings."),
    ("How many wings does a bee have?", "A bee has four wings."),
    ("How many wings does a butterfly have?", "A butterfly has four wings."),
    ("How many wings does a fly have?", "A fly has two wings."),
    ("How many eyes does a spider have?", "Most spiders have eight eyes."),
    ("How many humps does a camel have?", "A camel has one or two humps."),
    ("How many hearts does an octopus have?", "An octopus has three hearts."),
    ("How many legs does an insect have?", "An insect has six legs."),
    ("How many legs does an arachnid have?", "An arachnid, like a spider, has eight legs."),
    ("Is a spider an insect?", "No. A spider has eight legs, so it is not an insect. It is an arachnid."),
    ("Does a snake have legs?", "No. A snake has no legs. It moves by sliding its body along the ground."),
    ("Can a penguin fly?", "No. A penguin cannot fly, but it is a very good swimmer."),
    ("Is a dolphin a fish?", "No. A dolphin is a mammal. It breathes air."),
]

ADD_Q = ["What is {a} + {b}?", "What is {a} plus {b}?", "What's {a} + {b}?", "{a} + {b} = ?", "{a} + {b}?",
         "Calculate {a} + {b}.", "What is the sum of {a} and {b}?", "Add {a} and {b}.", "How much is {a} plus {b}?",
         "What do you get if you add {a} and {b}?", "what is {a}+{b}", "What is {wa} plus {wb}?"]
SUB_Q = ["What is {a} - {b}?", "What is {a} minus {b}?", "What's {a} - {b}?", "{a} - {b} = ?", "{a} - {b}?",
         "Calculate {a} - {b}.", "Take {b} away from {a}.", "What is {b} subtracted from {a}?",
         "How much is {a} minus {b}?", "What is {wa} minus {wb}?"]
MUL_Q = ["What is {a} times {b}?", "What is {a} x {b}?", "What is {a} * {b}?", "What's {a} times {b}?",
         "{a} x {b} = ?", "{a} * {b}?", "Calculate {a} x {b}.", "What is {a} multiplied by {b}?",
         "Multiply {a} by {b}.", "What is the product of {a} and {b}?", "How much is {a} times {b}?",
         "What is {wa} times {wb}?"]
DIV_Q = ["What is {a} divided by {b}?", "What is {a} / {b}?", "What's {a} / {b}?", "{a} / {b} = ?",
         "Divide {a} by {b}.", "How many times does {b} go into {a}?", "What is {wa} divided by {wb}?"]


def _q(templates, rng, a, b):
    t = rng.choice(templates)
    if "{wa}" in t and (a > 20 or b > 20):
        t = templates[0]
    return t.format(a=a, b=b, wa=NUM_WORDS[min(a, 20)], wb=NUM_WORDS[min(b, 20)])


def arithmetic(rng, n):
    """n question/answer pairs; small numbers (the ones a person asks a tiny model) dominate.
    Answers restate the sum, so the model reads its operands again before the result."""
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.38:                       # addition, mostly within 0..20
            hi = 10 if rng.random() < 0.45 else (20 if rng.random() < 0.7 else 99)
            a, b = rng.randint(0, hi), rng.randint(0, hi)
            q = _q(ADD_Q, rng, a, b)
            ans = rng.choice([f"{a} + {b} = {a + b}.", f"{a} plus {b} is {a + b}.", f"{a} plus {b} equals {a + b}.",
                              f"The answer is {a + b}. {a} + {b} = {a + b}."])
        elif r < 0.58:                     # subtraction, non-negative
            hi = 10 if rng.random() < 0.45 else (20 if rng.random() < 0.7 else 99)
            a = rng.randint(0, hi); b = rng.randint(0, a)
            q = _q(SUB_Q, rng, a, b)
            ans = rng.choice([f"{a} - {b} = {a - b}.", f"{a} minus {b} is {a - b}.", f"{a} minus {b} equals {a - b}."])
        elif r < 0.88:                     # times tables 0..12
            a, b = rng.randint(0, 12), rng.randint(0, 12)
            if rng.random() < 0.7:
                a, b = rng.randint(1, 10), rng.randint(1, 10)
            q = _q(MUL_Q, rng, a, b)
            ans = rng.choice([f"{a} x {b} = {a * b}.", f"{a} times {b} is {a * b}.", f"{a} times {b} equals {a * b}.",
                              f"{a} multiplied by {b} is {a * b}."])
        else:                              # exact division from the tables
            b = rng.randint(1, 10); c = rng.randint(0, 10); a = b * c
            q = _q(DIV_Q, rng, a, b)
            ans = rng.choice([f"{a} / {b} = {c}.", f"{a} divided by {b} is {c}.", f"{a} divided by {b} equals {c}."])
        out.append([(q, ans)])
    for _ in range(n // 8):               # counting, order, parity, doubling, word problems
        k = rng.randint(0, 99)
        c = rng.randint(0, 7)
        if c == 0:
            out.append([(f"What number comes after {k}?", f"{k + 1} comes after {k}.")])
        elif c == 1:
            out.append([(f"What number comes before {k + 1}?", f"{k} comes before {k + 1}.")])
        elif c == 2:
            out.append([(rng.choice([f"Is {k} even or odd?", f"Is {k} an odd number?", f"Is {k} even?"]),
                         f"{k} is {'even' if k % 2 == 0 else 'odd'}.")])
        elif c == 3:
            m = k + rng.randint(1, 9)
            x, y = (k, m) if rng.random() < 0.5 else (m, k)
            out.append([(rng.choice([f"Which is bigger, {x} or {y}?", f"Which number is larger, {x} or {y}?"]),
                         f"{m} is bigger than {k}.")])
        elif c == 4:
            m = rng.randint(1, 50)
            out.append([(rng.choice([f"What is double {m}?", f"What is twice {m}?"]), f"Double {m} is {2 * m}.")])
        elif c == 5:
            m = 2 * rng.randint(1, 50)
            out.append([(f"What is half of {m}?", f"Half of {m} is {m // 2}.")])
        elif c == 6:
            a_, legs, p = rng.choice([x for x in LEGS if x[1] in (2, 4, 6, 8) and not x[0].startswith(("a table", "a chair"))])
            m = rng.randint(2, 5)
            out.append([(f"How many legs do {m} {p} have?",
                         f"Each one has {legs} legs, so {m} {p} have {m} x {legs} = {m * legs} legs.")])
        else:
            a, b = rng.randint(1, 10), rng.randint(1, 10)
            thing = rng.choice(["apples", "sweets", "books", "balls", "cats", "pencils", "coins"])
            out.append([(f"I have {a} {thing} and you give me {b} more. How many {thing} do I have now?",
                         f"You have {a} + {b} = {a + b} {thing}.")])
    return out


def cap(s):
    return s[0].upper() + s[1:]


def more_facts(rng=None, reps=10, n_arith=40000):
    rng = rng or random.Random(0)
    out = []
    conts = sorted({v[1] for v in COUNTRIES.values()})
    opp = {}
    for w, o in OPPOSITES:
        opp.setdefault(w, o)
    for w, o in OPPOSITES:
        opp.setdefault(o, w)
    for _ in range(reps):
        for c, (k, o) in COUNTRIES.items():
            out.append([(rng.choice(CAPITAL_Q).format(c=c), rng.choice(CAPITAL_A).format(c=c, k=k))])
            if rng.random() < 0.3:
                out.append([(rng.choice([f"{k} is the capital of which country?", f"Which country has {k} as its capital?",
                                         f"Where is {k}?"]), f"{k} is the capital of {c}.")])
            if rng.random() < 0.3:
                t = rng.choice(CONTINENT_Q)
                if t.startswith("Is"):
                    o2 = o if rng.random() < 0.5 else rng.choice(conts)
                    q = t.format(c=c, o=o2)
                    a = f"Yes, {c} is in {o}." if o2 == o else f"No, {c} is in {o}, not {o2}."
                else:
                    q, a = t.format(c=c), f"{cap(c)} is in {o}."
                out.append([(q, a)])
        for w, o in opp.items():
            q = rng.choice(OPP_Q).format(w=w)
            out.append([(q, OPP_FIX.get(w, f"The opposite of {w} is {o}."))])
        for a_, n, p in LEGS:
            q = rng.choice(["How many legs does {a} have?", "How many legs has {a} got?", "How many legs do {p} have?",
                            "How many legs does {a} have?", "Number of legs on {a}?", "{a}: how many legs?"]).format(a=a_, p=p)
            if n == 0:
                ans = rng.choice([f"{cap(a_)} has no legs.", f"{cap(p)} have no legs."])
            else:
                ans = rng.choice([f"{cap(a_)} has {NUM_WORDS[n]} legs.", f"{cap(p)} have {NUM_WORDS[n]} legs.",
                                  f"{cap(a_)} has {n} legs."])
            out.append([(q, ans)])
        for a_, p, d in ANIMALS:
            out.append([(rng.choice(ANIMAL_Q).format(a=a_, p=p), d)])
        for t, d in THINGS:
            out.append([(rng.choice(THING_Q).format(t=t), d)])
        for nm, d in PEOPLE:
            out.append([(rng.choice(PEOPLE_Q).format(n=nm), d)])
        for lst in (SCIENCE_MORE, ARMS_WINGS):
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
    return out


if __name__ == "__main__":
    f = more_facts(random.Random(0), reps=1, n_arith=40)
    print(len(f))
    for c in random.Random(1).sample(f, 60):
        print(c)
