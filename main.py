"""Fastest Python factorer for up to 128 integers below 2^62.

Pipeline per number:
  1. Strip small prime factors with one gcd against a primorial chunk
     (primes <= 1000), instead of a trial-division loop.
  2. Perfect square / cube checks (isqrt, float cube root).
  3. Deterministic Miller-Rabin: classic small base sets below
     4759123141, the proven 7-base set for everything below 2^64.
  4. For composites, two more primorial gcd chunks (primes in
     (1000, 10000] and (10000, 30000]) strip mid-sized factors.
  5. Pollard-Brent rho (batch gcd every 128 steps).  If rho has not
     split the number after ~2046 evaluations the smallest factor is
     probably large, so one Pollard p-1 attempt with exponent
     lcm(1..5000) runs through the C implementation of pow(); on
     failure rho resumes exactly where it paused.

The chunk products and the p-1 exponent are embedded as hex literals
so no sieve or product tree is built at run time.

Why this shape: with at most 128 inputs, fixed startup cost matters as
much as per-number work, so everything expensive is precomputed offline
and parsing the hex literals is the only setup.  The gcd-against-a-
primorial trick replaces hundreds of Python-level trial divisions with
a single C-level gcd, and the mid-sized chunks only run for numbers
already known composite, so primes never pay for them.  Correctness
rests on the Miller-Rabin base sets being deterministic in their stated
ranges (the 7-base set covers all of 2^64, hence every legal input);
rho and p-1 only ever return factors verified by gcd, so they affect
speed, never correctness.  The rho budget before the p-1 attempt is
tuned so smooth p-1 factors are caught by one C pow() instead of a long
Python-level rho walk, while rho still resumes from its exact paused
state when p-1 fails, wasting no evaluations.
"""

import os
from math import gcd, isqrt

# Product of the primes <= 1000.
CHUNK1 = int(
    "be0f0c31d0243c3e18b15e7eb8fd4a97f3ae4a5a61753efe596658ed204dbc89152cce4f6d45ff31e75e47af0d9ee076"
    "9cc2359ed51b3d07670fa3841bfb1ab25c81a32286bc76a00d1099cda6579441ac501c02fc26f0af5f8cc3be08a0bf94"
    "463ca1907448cce8674a9e295c0ae0e69e87c82733ac3152cbb92ef1bcbd031323b19855bf71377f659746fb77fab506"
    "1f6f26bf8cac3eb81bfac313af73f48414820594f2bbfa1772ed42696",
    16,
)

# Product of the primes in (1000, 10000].
CHUNK2 = int(
    "2826cf2c5bcf1dd205c9ec7b5b9360afd8098eeb0220633031dccc23d7e4b24231a20c2dfbd41428fa3d488af20c3293"
    "a8bc101ebbf53975cbdafcbd43e246cfa61353f5d6c3071a278f3ebb46efd2dc288ccbbb580e91b870161fbf7a825748"
    "e70643b9c157695ff41158b7c1b5b7db2c667d6d9e61c2026a892298ed12443453d902647b87f9196d518cad03abc842"
    "8cd6fd66651c4e998be6081db858f136ea15f34c00ad5694b8e50e636a67947e09bbd6935237046f9c1de990c7b7165b"
    "ea8361e7c0319f5ecb4fb55e31a7590a0210d4def5202e6fcc5a6edcdb219af384f0b43fba0fdedd113f7c8d7e2037b8"
    "1a22842e4580272de9bc88236062461b5fe66f09e9353650265e098f7a72dc0e1892069f7cb28e8c02f192c8202ca8b8"
    "d17b4370d0b5841542c22cdabdffa0828f47830afa7a76e4b54ac13ec3b022cb9851ddb3cf965ccc7fd383a19c9f9d2f"
    "1e7db798ae9bd1c3ccfb2f940848313139b8107e2b258545ca52c49647aa706fc2f3d405f4b56ca345851c9cd6813fe7"
    "08eb7402ca67d925bf5ef7717ddeb3d51149c13b217903e3b81b42fecf98c2733ebace10457ea643ec71a6d00676d3ef"
    "fa88895916dd2b633e971f1fe61c2864b6ca93a1d20b5c0185abb0c0bdbe3f800876c77f88ac2d0be08741f0edaea72c"
    "6a38655fe4a000f1848185833a7a62e2aab60a2e8f0d13a2c2a71359d79e4aac779f25f654267d143f56d33521f1e26f"
    "139c58d32c3e62fe616e4b4c0e3a76a4a7b3679f19a2df7fc0c8828b460c4ea61d30fbb926a6eac4140bb738c894dac3"
    "f6cd1324fd1615e264abab4cfe28783d2ef9a97d33ce8b7e54537ab2e286cd08e6945364112579865f985d0c8d4d3057"
    "9f33c6d0f1b5e54dd23ecb3424bbc7d8bd1165338d6a6acad3696c73e90ecc7867a7482ca564462830039714d83e31f8"
    "b90da9ed4709e325cad9ec7fd67a28235f3998c918d505237e9baf23373bac09df7db3a458632dfeaaeef1b794ea6d8d"
    "f73499fc84cb771dde43bacbe5b61be658b9eb17846bfac5f7853b372f4c753b8618179bb5410fd790d0f1225056912c"
    "0c4b2bad61b98327ef04a50cf0a951e0eb5fe0c05d63b73c3a1b686a1b5189a732cfe0683bdbb9a5e2d3a0c8b7a0f50b"
    "f6572c7c2b3b391fbe0030f0a45396985f096f42086360344982af5766cea7d02f7677b570aa9406427f8a707e080b36"
    "8f5b28e88d0f1c0d53647c9efb3a4e8643e1a35fdce42f3a7a688d7f4d5d848e10b8aa4787cae2790c3945b14ad90d12"
    "a59b440911cd342c3a1fff27d723244d9c8d62f0cb123a7fc1fdb9d56bd74f9f08ef4dc46642f847a023dae4f0bd54f1"
    "44156836507ab4b984b0291e056bab86b2944c27b5a6f226be8c682b7f9affe7ef21034cc9654d0ab95e6419fabf0879"
    "8d22154a4048900f5a98960ca6b382696867681a1b8adf718234b15bc8a1faff1105f2caa0e50a83090329257b726d6e"
    "1a5f4ccc14c16fe28d4ad7efb2556122def1e592d0aad96d1e510ceef55f726379cd37e20ad25a2ffdb116d94522686f"
    "32086616a3b5af1a404e131e9a7233b7b660d24ea64be113f49d1a4bb6f6758b92b95b866b6d4ad90fd390bdefaf825e"
    "9603bf9a59785b4196de947c0490fe44c907e242f83d292ab381ddfb8cefd72f57cc16f4387eb231cfeb814ac07b83b9"
    "549de9184e1317fd2f1769abaf51a5c946c67efd88884a600e268f6cc07931a243b0b66d1cb74230968a10169c586518"
    "01244effafac7cd1b246803d4782371d534909bd1aa2159f004b9303276de80195734279f9c625b355613ff0c958a401"
    "b167ac9e2d4f087b05d3a7375c00dd7aa811d34bfa905259d0b1a21786890d00c35ed356bbc34561445884c0dd9ea243"
    "9825e09f355aff32be24a480cf0f567ad0ef9961b1dddca28401d180c5a10744f721943d509a0384bc1ecd7f81a9c52a"
    "89bd4c59f9c0ffcdca3b239c80853ad85dc60feaede11610a96a44e221f73df4c8d7d3aa3f05d9fd9a5f064a788e8519"
    "8c11b202bb3d5bda158453e23909840cb2322dc0254f1845f7f8b7c36fb52e79d651bc0b1df064ed11c4f6e33b577dc6"
    "4de08d6a14f7fe77b589e1e8d51227f66ad24b98c62f9ef59f8684e96fc3d53b12e2a397316cd6acdb5e35c19b19404a"
    "44178b893b11bbfa36b80b28bb47d41f31f891f1589a5adf2979c4132585f988477a3ecafa92168c5282c63d1372cba0"
    "5235970d0f21793dd114bf0a1bae18f5d639c6f302845cabc30faf739",
    16,
)

# Product of the primes in (10000, 30000].
CHUNK3 = int(
    "dab3464e77e80d0328aa6956da8f9ec26bb9a2ac1ff1e8cc1d58aeb1fa4d33ee01258293173254cc19b3e19c34983119"
    "b4ee8fee2f8a4feb5205fb06551f50b2067b380b7417ddb465f21e1259e343dd5d73f6afdd85d068516deecf29541bdc"
    "a01a5aee3fd12468da391f5f8565ed94cf6508860749373df243b823ef51ab2144f9b3928300c289ac73acebe6e7e349"
    "5dcb42e86ab509bc0fa137ef1531899d45702053f11c32654d8093fe38cafe068d6c48faeb55a398be63a562cdce1518"
    "2baaa0aded2235bee803a4d806a7bc505d595e318df7c2480a2c62f371e62e205213c84f9521b0bdcc192b986006ddba"
    "9582820bdf4989a25ab4d659d5a16f6e9865f44f5852910fa915f0314d5f8e6b1f46e088e42f9fd8dd9453cadacac0f0"
    "4cdfbeaa24a7a98a91c891249b6d9c99718ddaf6f8f55b23a2b3c48cfc4047ef01638e64a9e7c28fee31c92965fdd27a"
    "e357b40d867d945c08a5ed92932f95eac3ab138409d77c05d71e09c339315c27e616a8bd95128697e319b8e38686f2fc"
    "8ed8905616175725ab72e5c68a156167d1dff99ca362b4fcfd924d69b65cd82e61ee5bd494eed732fa67ab0a505b1b5e"
    "1269bc758514a205338a46c9e39885850e4d9a1f9aaed4fd63070a3b0a4253d3ab93331513a00b9bfc8b2baf99bfa065"
    "59587da9e8c6cc83b4a882ebecd5979493b8f968413efa3d40421ec79d3acca6a78d571b1596de1a51b496d9186902fa"
    "49bd722d79dbfad4c0601d8d8b56bbefa4f2330675913a6afab127c43fc53741004ee0062df9d33bf8957d25e000f372"
    "88d97f755d96ecd88ccef149886f64a298633e5f3c0772074e792ec7f32f36a47f61e653ec61ea65fc7625adfb7ffae5"
    "41307faa93a12ad62823118ec70b1d05b271373c13b23ed66ebf96e4de76a24849c3a4465f570e7d3d90d325edb9e79f"
    "91be13d96a866cc61b2dae1fd0a44516c0607eaea75db2a94c8f449ac9b9f70a1909b8704b6d5d4e773b4090f15d804c"
    "0bc2caa52b2fb8e64cd4f4ead91f59845971252e6da1aa1521585474b587520ed709fe43b5deda3517388c57177f6d6a"
    "cc9d31de3e6ad98e9218a3c9ae102da04f370b610edfd2ea43b04ce2cc7041b0d6c14182bdadbe655be8f455943c031f"
    "dcfb4117a9edc6cae004f6792831c1d938ea255d8e63ea2a0ce8c0d867c4d9d47adfb584bc8b3bb052735c2bc25becd4"
    "3701ea1421f76ca3d3aca1ac325082f392307253a4b95718308e9d14da2eb7b741200bf906cb4c5f679fa1e3ad85279e"
    "e89207f6241481969ea7f31c3bc926d64060852455977aff87db67d80b9dd34362398a442ea038eb4a90d01f5fa22cf1"
    "a03985bc54d7fa8e3d88a91370e3728b314dcfdd8c5b96f6871ec22d2e6c9b3470d6e21f8ed5c8940a0f241fbf4b51c9"
    "08944cf1c7dbd4bfd094ccfeccd82c0743e63b5e422c6897d05404ae6276b36a30a610b7656ec8b991552bbd3b5cf9c4"
    "d760a34204be5c86f13fe46742f3461ded3fb7f23c8a4986098f7b2067ce1a8266712306e8155949ef39385dc1143b95"
    "bdb481256713aeeaac09d8254c80bfc72abeb58bf1c54d1f394aa99e8e6c7bced52b5563063b90c177d4e5bbc9304478"
    "332a2ed8ef99b76522fb3c491fd38277f701b3419ae6d9a3d56b86a9aa10ae5af22fffcbf0bb18530a44c9094d2bf6e2"
    "54b5d9ff619cedae09d6fd397bdca1ba835974c4c0f862c025eee8d025b43b09f0d859184722a691d7b77973ad701c65"
    "efedf74a6408bd8effa5c36479f44b3ed1324babd7f356fb6847ba392fc588462da14bf38526d0d622ca59181d7e9356"
    "3cd444f271ed1e2a8bbb5ffd520e19572c810458bbd739d452460092541892152efa002f1295385aa6c3a58459ef9b6f"
    "1d9b51bafba4d06d02ded5eac956eff2567c1b3df3deeac67e73ae8fa2f22537f7a81e2ef0ee06673f5df366ac19126d"
    "04a68f9f0cf331af1f669743ffa9f161074a41c5f894f408c49b6bcf29ed605dad3d826ff00e46e3b8ac525546ca78b6"
    "61d47dd553d9d267b562e1f4b85ed0e5eda462fd7d73a19d98498ad5240b6da54b3add4ea38ef038b578a03b0f886c08"
    "2dbf7efc1bd8f746a76f6d37c44ae4ee7b6281fdfd501f4b60380a7edf1a2b940a68acfd3b39da577fdce1b72bf52198"
    "e3557676a7c25dcd47250a3190b966f004ded3fc16e4c02a01201cc74ae2a76eadd67abefe153dffe4e05bc09cec0a35"
    "23a0b42aed0ebb0dc3ad46493221bc8e3f69a259765c2c6dd87fb6983c241534ed97844830a1c6af8c5873f83ca14af0"
    "3e1234c5bd0de01d6abbef3d95b09f447458ef188b12e2d773ba6e07e147364ebadf75a985d203046701bc17707a9adb"
    "61a7454c46a3974f93b80b3ee25ecbbcf0f37472905699c9eb2dbb3262adda6a56d56b15d5f06f4213a3ed8c9cd75d4a"
    "e968f4c5d61d4aad9db0dc6c78344fba3c613066223178a0f02bd6acd5fa446da2ceb104e0198e1db82a2eebe7d32e19"
    "c46d5b66b08ac0e54a67a1c25dc7b0f3b53f4d7c20a8558a508bc3d2173b7f1e57c30d61d37937a890aa83326af041c9"
    "100f6d9e88df314b7b6c4406ab0b09d2a565e6d5b8f04fc57c4f2ec2271d73a45f2f96a54b3327d37999e55c463b6779"
    "584dc5933e44869f105229aec4ac05534204e48bcddd95f3c2b7e2ddb6a8377a6207596983c9f0eb1519e11ae4071a50"
    "15515c78c2aa6ff535a94e39028998ba53bb676798cc290da43e69e976edb94a8f571dfd0e4e14fe8c625977ae8a2199"
    "1265a5e340f24967a2f69e5e0603e6fa56170c461e4acf31ffe26adc7abf29fbfcbba5988da7363c435f29ea4431f2ab"
    "9fef1502b02f966cc58681844cf80cbcedd91efdcedd4ee9a82166ae624cff9de4e70b74b1cd60451d67ec522fc91b12"
    "96e7041313968de993a4079c810361470cbd3ae6e96c776a9bcb4406ad83a1194efd5a334b608c7e7151c03c94cb868f"
    "cf3672d4d1ec733293e2fbbd76910e93a0080be0fff624147b8b3c51e215c8623d26780188ed868b850128a3df8a2ec4"
    "43560d6377d89579b0ab8957ad1891d7687893b6f6535ada43ede92c3c7be97bf92ff296c9222db0285aa8d158203ca1"
    "9e2e0b7c1df3f49fc54e8a2b9e2291607332bbb41fe0a5224a36aa232c7a9c50170372a8f4589bc18a3eb8dab72d5513"
    "f6aed9081064c42222cc3b54462bd78285d7f2ade39901fff1402a128a6782f5e5a0fb36abc90daa9e39a563d3986160"
    "007b6fe20eceab1191de7922213d32f1ca245d72f3ba4c5e47442a66eb36591d528219a72bf9e8ac3381f0e037408db6"
    "9e9e4f5822f510d7d00d2bf0f422c308385d1964e95060c38057071dea8fd02ae948bcb47433826436b480b0059ad411"
    "05bc5270c82ed8bb981d37ad2568808b9ba7968453892a6b25ea72a9dbf1f2d9c62f2fcb72509949c30cfcc165758ec1"
    "4d1f624170f9b0308e2ec499a9bb67ef9b1f4e1a0307babe1670f4df47c3c09a1eab74f04a258fa9fe5c72cb5a449082"
    "43488d02e923abc310eeaa641c4774ac28d4b32c1527a39180581281e97b1780120bb83c1d06f3172d599357f4818746"
    "07de55d1e79b5d6ccbd317ab5d7e8fbc165026617529187e3aed1611473a618c196e6f29cbe493ba35f0c98b8010f775"
    "5e382870f77f46f8495556a51412f12caeb8f529ddb110b480f277bf9ad090c0022aae893db8b64f2b28077ff565146b"
    "ee839b48d133ff7bf4772f9a3ad8127769b19fff486b55f1f1960b267c73b4105ffce8e39f38b5ca42c22d5e4ef1d051"
    "8ff474fbfc734cf5e80ec12c17da2becabd833751c4de507ac78be0ec45131955ba56697119599d1b20548d037acd16a"
    "722ed729e1f2aaa0d6d6b19294d4dee8a84bd5d82e978991ae1c76b73ba8a07faa10343f792dc099da7a8f345cab5de3"
    "22e2520373ad46d3296d7eda3e1d92075580c58ec0dbe062baa4c647ef48fcb12911b578acaf44320852d7d944d65a43"
    "da23b5aaf549004eae943f12e72f03c638291235df98af9cc17f08780e4b6dcec576e1bd38cda0f02bc2b671128b303a"
    "1b70668cc89ef3edf4d1c847ca84f574e062c73db6f3be672c4b968305b7760b77650eb760cfe3489af48beabb736620"
    "f2653995edd0b01b480edd99998466f429f0003c972de1a80fe19e86e24272635a6b0a1e04b50e650c953ff9862fec98"
    "b3bfd5cfd260e7741a4719fd67ebe1ae276b17aa10cd44196124d00a3779386504f1da85cd921ee399ce9158111d17b2"
    "99e982e9e00bb84921f1d0f167fe8a9a07f6f6f5aac953d58b1478eb9e6a2ea9768325c008fb702551e1aa0669420448"
    "9ab6e6a6dc6381b8778eef485a19865b777753b593ffc8ffe314efff69e61e0efb00e4bdd1003a86bc7ea8252eb839d3"
    "ccbebb5145c3064e5affca085a6ca31d46a57b411a7b4ac4a63567869767119fcaf0d76a167ccb7a40fce3fb003eeeab"
    "83e69d5a039e5e391a2c065005a329e8d2b0276abab384845ee114d37b7abcf82102d819b07b768d57027517a6b48366"
    "e1d52594e9414e6e5ff663f5794f9e252e4894289ee0ce46d92f65fadae6ccc7fab3c50b46b98df69884f514a26b5fce"
    "79def14eca7176a181bc22d4f3d3281c0aa8ae396501576be2b3415428245684496174c6ed138b1715caade8e33812c0"
    "3f9b13dca6629d5bec869620594b5214ab01f69434de1bfec8e6082e2f428eab4a582ee556d8e53b46c9a9ca91501973"
    "fb6cae1f4af376b4ff4b1ff8485f70e850953bbbca309e2d5445c7e1521a7e1e589a0c1e797fe7c3277aef8753a309f9"
    "702e2dfa3fe229170c720e3970755adeef63d33fea372161447a92db2ac99f97e1966ce2e996c72ff7899559ed23b46f"
    "7be78428e23416b2b8e5a97795c33d0f76f06211094d85fc5d82eb7c8a7b4b991720b1d1e9bf07ce043d91f04a83e01c"
    "7d65cbaf73d6d23f8215c75dc33c3a0fb07275946781093bc29d8bc9d86ac05086c12756f86fa52dfe829423cfb1110b"
    "90f16f0830a46c2da3892daeef19b5449ad4302b62d72035bb6a14221",
    16,
)

# lcm(1..5000), the Pollard p-1 stage-1 exponent.
LCM5000 = int(
    "5c849d3f7b1301f3e296b1bb6a844d60f114eee385099da9af2d61e32d75c44a920d599cdc08aad7a1481607f536e2ab"
    "1014f359f5199795da3274e43417f5b4c1984d9103f3d09a67cc314cfab8a1e75638abf100798891aa51e5fe72ee6ed5"
    "edb88c342a4bf95c71664c03b3fcdca6f420f08e17d1faa77c86a0ee4f07e04beb764ccf291e4bc12f750fc16f2c3b61"
    "697548e3747c415ed48288eea44518360daa8728baaf1d83137e2f65aa395cd85d8297e10cfdaea779b900717f420277"
    "b23874b6beb69d5d505ff66674237b5f9915d9cc3af0f2b442adad1cd3eb6a9e6168b505308634ce72f7b45fc2ca7273"
    "5ac6a4ef800a267df69f0b3c4320cfc4587114f2f5883d63727ab6710cd0316c16ceef4f95a13647c64f0415ef49c285"
    "b6186334ba8e93ea60006e3acf340a7ad63fdc0dfb47a8e85ccfb5995e96cdc74337e71196d3fd2b684a97db6a9ea4c4"
    "00259b3c8a4e8e2fd673487755e71671f861a806c610a9bce94aa01cbc474823d0466bf54dd3d65a98015e56365c9035"
    "8c3900dde06b61f6d4a44d3b50805f2be8b43baa4106388415e2da65ff9efab77c44e0ef6abec7cefcba297e46128c02"
    "47c0497c6152b8ac300293693d1e9a10b0491362eb4e4b88a031aff1c7d20d31e600186d99760d4d918fd754a93db2a4"
    "65bbb52a3f9dd4c3d3a73e4279845ac34e11e45472abb868c80f14191a9ab4cde8b828ecb53659e300db665887fa4067"
    "5d5ec26907bd56b9261efaf43b31a19e279eb57b03a9e8f4b328f1ca697554b0d38dc8c7125265e28ffbdff7c5f12653"
    "dc30a1ab8da7933590a19b916a4a5d7617cb200aad1785d338b15de6dc4c58a776545ced8162da674760dcdda408c08b"
    "8d0a2a54ffff2c2da6701165763849d39ea4b9c38d119fe876896e04646977dc45921f8606f69ae957b6e431b04953b9"
    "3c802c1937cb514e3cd3670e7ba4fa2ed700edf413359846cb59bee237b1abbbf8fd6b190a840f3b9ee1d3f1ccf8a2fa"
    "cfe9e1e0774e02425a85d39b85b42ad6d5100e9fd8da3f3f79973e1e5a2c542a863f23f15428da17d92cf4bb5826e785"
    "9f7e4780c7c221b645ed522428c914ad5c94888d856b8dc6c0bc95aa8cf07cff16a0720458bec5d40ec93d2af8b480f0"
    "2e9c30e7a2eca80f54d46d863bbcf64e2097391f8950528a43cbf93520a5ae9a0a9aa6bf0640b1db147f5414f13e3012"
    "0f6a18a5fc7ccfeded6e95301d31e500ef5ad5cf66f4fb70548ccac5537a7b2474ea38bf000",
    16,
)

PRIMES1000 = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211,
    223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283,
    293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379,
    383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461,
    463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563,
    569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643,
    647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739,
    743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827, 829,
    839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937,
    941, 947, 953, 967, 971, 977, 983, 991, 997,
]


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2^64."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n < 2047:
        bases = (2,)
    elif n < 1373653:
        bases = (2, 3)
    elif n < 9080191:
        bases = (31, 73)
    elif n < 25326001:
        bases = (2, 3, 5)
    elif n < 3215031751:
        bases = (2, 3, 5, 7)
    elif n < 4759123141:
        bases = (2, 7, 61)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def brent_rounds(n, y, r, q, c, budget):
    """Run Pollard-Brent rounds on n, resuming from state (y, r, q).

    Returns (g, y, r, q): g is a nontrivial factor, g == n when this
    polynomial failed, or g is None when the evaluation budget ran out
    at a round boundary (state can be resumed later).  budget == 0
    means no limit.  Batch gcd every 128 steps.
    """
    evals = 0
    _gcd = gcd  # local binding: called once per batch in the hot loop
    while True:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        evals += r
        k = 0
        g = 1
        while k < r:
            ys = y
            lim = 128 if r - k > 128 else r - k
            for _ in range(lim):
                y = (y * y + c) % n
                q = q * (x - y) % n
            evals += lim
            g = _gcd(q, n)
            if g != 1:
                break
            k += lim
        if g == 1:
            r *= 2
            if budget and evals >= budget:
                return None, y, r, q
            continue
        if g == n:
            # Batch overshot: replay it one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = _gcd(x - ys, n)
        return g, y, r, q


def split(n):
    """Return a nontrivial factor of composite n."""
    c = 1
    while True:
        g, y, r, q = brent_rounds(n, 2, 1, 1, c, 2046)
        if g is None:
            # Smallest factor is probably large: one p-1 attempt.
            g = gcd(pow(2, LCM5000, n) - 1, n)
            if 1 < g < n:
                return g
            if g == n:
                g = gcd(pow(3, LCM5000, n) - 1, n)
                if 1 < g < n:
                    return g
            g, y, r, q = brent_rounds(n, y, r, q, c, 0)
        if 1 < g < n:
            return g
        c += 1


def extract(n, chunk, hi, out):
    """Divide out every prime factor of n that lies in this chunk.

    chunk is the squarefree product of the chunk's primes and hi is
    the largest of them.  Appends the factors (with multiplicity) to
    out; returns (remaining n, whether anything was extracted).
    """
    g = gcd(n, chunk)
    if g == 1:
        return n, False
    # g is the product of the distinct chunk primes dividing n.
    facs = []
    stack = [g]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if 1000 < m <= hi:
            # Two chunk primes would multiply past hi, so m is prime.
            facs.append(m)
            continue
        if m < 1009 * 1009:
            for p in PRIMES1000:
                if p * p > m:
                    break
                while m % p == 0:
                    facs.append(p)
                    m //= p
            if m > 1:
                facs.append(m)
            continue
        if is_prime(m):
            facs.append(m)
            continue
        d = split(m)
        stack.append(d)
        stack.append(m // d)
    for p in facs:
        while n % p == 0:
            n //= p
            out.append(p)
    return n, True


def factor(n):
    """Return the prime factors of n in non-decreasing order."""
    out = []
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        m, _ = extract(m, CHUNK1, 1000, out)
        if m == 1:
            continue
        r = isqrt(m)
        if r * r == m:
            stack.append(r)
            stack.append(r)
            continue
        cr = round(m ** (1 / 3))
        if cr > 1 and cr * cr * cr == m:
            stack.append(cr)
            stack.append(cr)
            stack.append(cr)
            continue
        if m < 1009 * 1009 or is_prime(m):
            out.append(m)
            continue
        # Composite with no factor <= 1000: strip mid-sized factors.
        changed = False
        m, hit = extract(m, CHUNK2, 10000, out)
        changed = changed or hit
        if m == 1:
            continue
        if m < 10007 * 10007:
            out.append(m)
            continue
        m, hit = extract(m, CHUNK3, 30000, out)
        changed = changed or hit
        if m == 1:
            continue
        if m < 30011 * 30011:
            out.append(m)
            continue
        if changed:
            r = isqrt(m)
            if r * r == m:
                stack.append(r)
                stack.append(r)
                continue
            if is_prime(m):
                out.append(m)
                continue
        d = split(m)
        stack.append(d)
        stack.append(m // d)
    out.sort()
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    values = list(map(int, data.split()))
    count = values[0] if values else 0
    numbers = values[1:1 + count]
    cache = {}
    lines = []
    for x in numbers:
        line = cache.get(x)
        if line is None:
            line = " ".join(map(str, factor(x)))
            cache[x] = line
        lines.append(line)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as fh:
        fh.write(("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    main()
